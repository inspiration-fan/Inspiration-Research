//! Live bounded search. See the accompanying README for the calibrated menu.
use rust_triton::{
    Buffer, Compiler,
    cuda::Context,
    graph::{Backend, BinaryKernel, Cuda, Domain, Graph, StageSchedule},
    kernel,
};
use std::{io, time::Instant};

#[kernel]
fn reglu(x: Buffer<f32>, z: Buffer<f32>, y: Buffer<f32>, n: u32) {
    let i = indices(256);
    let a = load(x, i, i < n);
    let b = load(z, i, i < n);
    store(y, i, maximum(a, 0.0) * b, i < n);
}
#[kernel]
fn swiglu(x: Buffer<f32>, z: Buffer<f32>, y: Buffer<f32>, n: u32) {
    let i = indices(256);
    let a = load(x, i, i < n);
    let b = load(z, i, i < n);
    store(y, i, a / (1.0 + exp(-a)) * b, i < n);
}
#[kernel]
fn geglu(x: Buffer<f32>, z: Buffer<f32>, y: Buffer<f32>, n: u32) {
    let i = indices(256);
    let a = load(x, i, i < n);
    let b = load(z, i, i < n);
    let t = (a + 0.044715 * a * a * a) * 1.59576912;
    store(y, i, a / (1.0 + exp(-t)) * b, i < n);
}

const CFG: [([usize; 3], u8, u8); 6] = [
    ([16, 16, 64], 1, 3),
    ([32, 32, 64], 4, 3),
    ([32, 32, 16], 2, 2),
    ([64, 32, 32], 4, 3),
    ([32, 64, 32], 4, 3),
    ([64, 64, 32], 4, 3),
];
fn option(i: usize) -> StageSchedule {
    let (tile, w, s) = CFG[i];
    StageSchedule::new().tile(tile).warps(w).stages(s)
}
fn gate(q: usize, a: f64, b: f64) -> f64 {
    match q {
        0 => a.max(0.) * b,
        1 => a / (1. + (-a).exp()) * b,
        _ => {
            0.5 * a
                * (1. + ((2. / std::f64::consts::PI).sqrt() * (a + 0.044715 * a.powi(3))).tanh())
                * b
        }
    }
}
fn mm(a: &[f64], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut y = vec![0.; m * n];
    for i in 0..m {
        for t in 0..k {
            let x = a[i * k + t];
            for (d, &w) in y[i * n..][..n].iter_mut().zip(&b[t * n..][..n]) {
                *d += x * f64::from(w)
            }
        }
    }
    y
}
fn sample(
    mut seed: u32,
    m: usize,
    k: usize,
    h: usize,
    p: usize,
    f: bool,
    q: usize,
) -> (Vec<Vec<f32>>, Vec<f64>) {
    let mut gen_values = |n| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) % 15) as f32 - 7.) / 32.
            })
            .collect::<Vec<_>>()
    };
    let x = gen_values(m * k);
    let a = gen_values(k * h);
    let b = gen_values(if f { k * h } else { m * h });
    let xx: Vec<_> = x.iter().map(|&v| v as f64).collect();
    let z = if f {
        mm(&xx, &b, m, k, h)
    } else {
        b.iter().map(|&v| v as f64).collect()
    };
    let y: Vec<_> = mm(&xx, &a, m, k, h)
        .into_iter()
        .zip(z)
        .map(|(v, w)| gate(q, v, w))
        .collect();
    if f {
        (vec![x, a, b], y)
    } else {
        let d = gen_values(h * p);
        let out = mm(&y, &d, m, h, p);
        (vec![x, a, b, d], out)
    }
}
const REPEATS: usize = 8;
fn main() -> io::Result<()> {
    let reverse = std::env::args().nth(1).unwrap() == "1";
    let ctx = Context::new(0)?;

    let compiler = Compiler::new(format!("live-cache-{}", reverse as u8))?;
    // The calibration file contains the anchor followed by the other two members.
    let profile = std::fs::read_to_string("palette.txt")?;
    let axes = profile
        .split_whitespace()
        .map(|s| s.parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(axes.len(), 3);
    let anchor = axes[0];

    let mut cases = vec![];
    let hold = true;
    for m in if hold { [32, 128, 384] } else { [16, 96, 257] } {
        for (k, h, p) in if hold {
            [
                (256, 1024, 256),
                (1024, 256, 1024),
                (192, 768, 384),
                (511, 257, 513),
            ]
        } else {
            [
                (128, 512, 128),
                (512, 128, 512),
                (320, 640, 320),
                (255, 513, 257),
            ]
        } {
            for f in [false, true] {
                for q in 0..3 {
                    cases.push((m, k, h, if f { h } else { p }, f, q));
                }
            }
        }
    }
    if reverse {
        cases.reverse();
        for triple in cases.chunks_mut(3) {
            triple.reverse()
        }
    }
    let mut carry = (0, 0);
    println!("pass,m,k,h,p,fork,gate,i,j,tried,max_error,tune_us,samples_ns");
    for (m, k, h, p, f, q) in cases {
        let g = Graph::new();
        let x = g.input("x", [m, k]);
        let a = g.input("a", [k, h]);
        let u = x.matmul(a);
        let z = if f {
            x.matmul(g.input("b", [k, h]))
        } else {
            g.input("b", [m, h])
        };
        let spec: BinaryKernel = [reglu, swiglu, geglu][q];
        let c = u.custom_binary(
            z,
            spec.symbol(),
            256,
            match q {
                0 => |v: f32, w: f32| v.max(0.) * w,
                1 => |v: f32, w: f32| v / (1. + (-v).exp()) * w,
                _ => {
                    |v: f32, w: f32| v / (1. + (-1.59576912 * (v + 0.044715 * v * v * v)).exp()) * w
                }
            },
        );
        let y = if f { c } else { c.matmul(g.input("d", [h, p])) };
        let v = if f { z } else { y };
        let (inputs, reference) = sample(if reverse { 903 } else { 17 }, m, k, h, p, f, q);
        // Each binary kernel reads two dense inputs and writes every output once.
        // All use 256 lanes with an explicit tail mask and never alias the output.
        let cuda = unsafe { Cuda::new(&ctx, &compiler).with_experts(&[spec.into()]) };
        let stream = ctx.stream()?;
        let args = inputs
            .iter()
            .map(|v| ctx.upload(v))
            .collect::<io::Result<Vec<_>>>()?;
        let views = args.iter().collect::<Vec<_>>();
        let poison = vec![f32::NAN; m * p];
        let out = ctx.upload(&poison)?;

        let began = Instant::now();
        let mut peak = 0f64;
        let mut observations = vec![];
        let mut retained = vec![];
        // Proposal timing and deployment share the same checked bindings.
        let mut probe = |i: usize, j: usize| -> io::Result<(usize, usize, u128)> {
            let plan = y
                .schedule()
                .stage(u, option(i))
                .stage(v, option(j))
                .stage(c, StageSchedule::new().warps(4).stages(1))
                .workspace_limit(4 * m * (h + h.max(p)))
                .build()?;
            assert_eq!(plan.kernels().len(), 3);
            assert_eq!(
                plan.kernels()
                    .iter()
                    .filter(|s| matches!(s.domain, Domain::Expert { .. }))
                    .count(),
                1
            );
            let dots: Vec<_> = plan
                .kernels()
                .iter()
                .filter(|s| matches!(s.domain, Domain::Matmul { .. }))
                .map(|s| (s.tile, s.warps, s.stages))
                .collect();
            assert_eq!(dots, vec![CFG[i], CFG[j]]);

            let program = cuda.compile(&plan)?;
            let bound = program.bind(&stream, &views, &out)?;
            let ready = bound.prepare()?;
            // Captured pointers and module remain live through synchronization.
            let cg = stream.capture(|| (0..REPEATS).try_for_each(|_| unsafe { ready.submit() }))?;
            out.copy_from(&poison)?;
            unsafe { cg.replay()? };
            stream.synchronize()?;
            for (r, d) in reference.iter().zip(out.download()?) {
                let delta = (r - d as f64).abs();
                assert!(delta <= 2e-4 + 2e-4 * r.abs());
                peak = peak.max(delta)
            }
            for _ in 0..5 {
                unsafe { cg.replay()? }
            }
            stream.synchronize()?;
            let mut ts = (0..12)
                .map(|_| {
                    stream
                        .measure(|| unsafe { cg.replay() })
                        .map(|x| x.as_nanos())
                })
                .collect::<io::Result<Vec<_>>>()?;
            ts.sort();
            let time = ts[5] + ts[6];
            assert!(time > 0);
            drop(cg);
            drop(ready);
            drop(bound);
            retained.push(program);
            Ok((i, j, time))
        };
        if q == 0 {
            observations.push(probe(anchor, anchor)?);
            for &s in &axes[1..] {
                observations.push(probe(s, anchor)?);
                observations.push(probe(anchor, s)?);
            }
            let i = observations
                .iter()
                .filter(|v| v.1 == anchor)
                .min_by_key(|v| v.2)
                .unwrap()
                .0;
            let j = observations
                .iter()
                .filter(|v| v.0 == anchor)
                .min_by_key(|v| v.2)
                .unwrap()
                .1;
            if i != anchor && j != anchor {
                observations.push(probe(i, j)?);
            }
        } else {
            observations.push(probe(carry.0, carry.1)?);
        }
        drop(probe);
        let sel = (0..observations.len())
            .min_by_key(|&i| observations[i].2)
            .unwrap();
        let (i, j, _) = observations[sel];
        if q == 0 {
            carry = (i, j)
        }
        let tune = began.elapsed().as_micros();
        let signature = observations
            .iter()
            .map(|(i, j, t)| format!("{i}{j}:{t}"))
            .collect::<Vec<_>>()
            .join("|");
        let winner = retained.swap_remove(sel);
        let binding = winner.bind(&stream, &views, &out)?;
        let ready = binding.prepare()?;
        let cg = stream.capture(|| (0..REPEATS).try_for_each(|_| unsafe { ready.submit() }))?;
        for _ in 0..5 {
            unsafe { cg.replay()? }
        }
        stream.synchronize()?;
        let mut samples = vec![];
        for _ in 0..36 {
            samples.push(
                stream
                    .measure(|| unsafe { cg.replay() })?
                    .as_nanos()
                    .to_string(),
            )
        }
        stream.synchronize()?;
        let ns = samples.join(" ");
        println!(
            "{},{m},{k},{h},{p},{},{q},{i},{j},{signature},{peak},{tune},{ns}",
            reverse as u8, f as u8
        );
    }
    Ok(())
}
