//! Compile and run as in README.md. Use a fresh cache for each pass.
use rust_triton::{
    Buffer, Compiler,
    cuda::Context,
    graph::{Backend, BinaryKernel, Cuda, Domain, Graph, Optimization, StageSchedule},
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
    let compiler = Compiler::new(format!("auto-cache-{}", reverse as u8))?;
    let mut cases = vec![];
    for m in [16, 96, 257] {
        for (k, h, p) in [
            (128, 512, 128),
            (512, 128, 512),
            (320, 640, 320),
            (255, 513, 257),
        ] {
            for f in [false, true] {
                for q in 0..3 {
                    cases.push((m, k, h, if f { h } else { p }, f, q));
                }
            }
        }
    }
    if reverse {
        cases.reverse()
    }
    println!(
        "pass,m,k,h,p,fork,gate,method,nplans,added,proxy_space,attempts,rejected,new_trials,new_winner,launches,bytes,plan,max_error,tune_us,samples_ns"
    );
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

        let expr = match q {
            0 => u.relu() * z,
            1 => u.silu() * z,
            _ => {
                u / ((-(u + u * u * u * g.scalar(0.044715)) * g.scalar(1.59576912)).exp()
                    + g.scalar(1.))
                    * z
            }
        };
        let d = if f { z } else { g.input("d", [h, p]) };
        let (inputs, reference) = sample(if reverse { 903 } else { 17 }, m, k, h, p, f, q);
        let host = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
        // 256 lanes with masked tails, disjoint outputs, read-only input buffers.
        let expert = unsafe { Cuda::new(&ctx, &compiler).with_experts(&[spec.into()]) };
        let auto = Cuda::new(&ctx, &compiler);
        let mut programs = vec![];
        let mut meta = vec![];
        let mut methods = ["expr", "local", "expert", "both", "grid", "seed", "fixed"];
        if reverse {
            methods.reverse()
        }
        for method in methods {
            let custom = !matches!(method, "expr" | "local");
            let pin = matches!(method, "local" | "both" | "fixed");
            let mid = if custom { c } else { expr };
            let y = if f { mid } else { mid.matmul(d) };
            let cuda = if custom { &expert } else { &auto };
            let mut s = y.schedule().workspace_limit(4 * m * (h + h.max(p)));
            if pin {
                s = s.stage(u, option(2))
            }
            if custom {
                s = s.stage(c, StageSchedule::new().warps(4).stages(1))
            }
            let req = s.lower()?;
            let budget = match method {
                "grid" => Optimization::Balanced,
                "seed" | "fixed" => Optimization::Fast,
                _ => Optimization::Adaptive(6),
            };
            let start = Instant::now();
            let choice = req.tune(cuda, &host, budget)?;
            let total = start.elapsed().as_micros();
            assert!(!choice.reused, "cache hit {method}");
            let caps = cuda.capabilities();
            let count = req.candidates(caps, budget)?.len();
            let grid = req.candidates(caps, Optimization::Exhaustive)?;
            let new = |plan: &rust_triton::graph::Plan| {
                !grid.iter().any(|p| p.kernels() == plan.kernels())
            };
            let mut novel = 0;
            let mut rejected = 0;
            for t in &choice.trials {
                novel += new(&t.plan) as usize;
                if let Err(e) = &t.result {
                    rejected += 1;
                    eprintln!("rejected {method} {e}")
                }
                let ks = t.plan.kernels();
                assert!(t.plan.workspace_bytes() <= 4 * m * (h + h.max(p)));
                if pin {
                    let a = ks
                        .iter()
                        .find(|a| matches!(&a.domain, Domain::Matmul {b,..} if a.inputs[b.argument]==req.ir().inputs()[1]))
                        .unwrap();
                    assert_eq!((a.tile, a.warps, a.stages), CFG[2])
                }
                assert_eq!(
                    ks.iter()
                        .filter(|s| matches!(s.domain, Domain::Expert { .. })
                            && s.warps == 4
                            && s.stages == 1)
                        .count(),
                    custom as usize
                );
            }
            let a = &choice.plan;
            let sig = a
                .kernels()
                .iter()
                .map(|k| {
                    format!(
                        "{:?}.{}x{}x{}.{}w{}s",
                        k.algorithm, k.tile[0], k.tile[1], k.tile[2], k.warps, k.stages
                    )
                })
                .collect::<Vec<_>>()
                .join("|");
            let added = choice.space.as_ref().map_or(0, |s| s.added);
            let product = choice
                .space
                .as_ref()
                .and_then(|s| s.combinations)
                .unwrap_or(0);
            meta.push((
                format!(
                    "{method},{count},{added},{product},{},{rejected},{novel},{},{},{},{sig}",
                    choice.trials.len(),
                    new(a) as usize,
                    a.kernels().len(),
                    a.workspace_bytes()
                ),
                total,
            ));
            programs.push(choice.artifact);
        }
        let stream = ctx.stream()?;
        let args = inputs
            .iter()
            .map(|v| ctx.upload(v))
            .collect::<io::Result<Vec<_>>>()?;
        let views = args.iter().collect::<Vec<_>>();
        let poison = vec![f32::NAN; m * p];
        let out = ctx.upload(&poison)?;
        let bound = programs
            .iter()
            .map(|p| p.bind(&stream, &views, &out))
            .collect::<io::Result<Vec<_>>>()?;
        let ready = bound
            .iter()
            .map(|b| b.prepare())
            .collect::<io::Result<Vec<_>>>()?;
        // All buffers, modules and bindings outlive replay and the final synchronization.
        let graphs = ready
            .iter()
            .map(|b| stream.capture(|| (0..REPEATS).try_for_each(|_| unsafe { b.submit() })))
            .collect::<io::Result<Vec<_>>>()?;
        let mut err = vec![0f64; 7];
        let mut times = vec![vec![]; 7];
        let result = (|| -> io::Result<()> {
            for id in 0..7 {
                out.copy_from(&poison)?;
                unsafe { graphs[id].replay()? };
                stream.synchronize()?;
                for (r, d) in reference.iter().zip(out.download()?) {
                    let delta = (r - d as f64).abs();
                    assert!(
                        delta <= 2e-4 + 2e-4 * r.abs(),
                        "error {delta} actual {d} ref {r}"
                    );
                    err[id] = err[id].max(delta);
                }
            }
            for t in 0..5 + 35 {
                for j in 0..7 {
                    let id = (j * 13 + t * 3) % 7;
                    let id = if reverse { 6 - id } else { id };
                    if t < 5 {
                        unsafe { graphs[id].replay()? }
                    } else {
                        let ns = stream
                            .measure(|| unsafe { graphs[id].replay() })?
                            .as_nanos();
                        assert!(ns > 0);
                        times[id].push(ns);
                    }
                }
                stream.synchronize()?;
            }
            Ok(())
        })();
        stream.synchronize()?;
        result?;

        for id in 0..7 {
            let us = times[id]
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            println!(
                "{},{m},{k},{h},{p},{},{q},{},{},{},{us}",
                reverse as u8, f as u8, meta[id].0, err[id], meta[id].1
            );
        }
        eprintln!("done {m} {k} {h} {p} {f} {q}");
    }
    Ok(())
}
