#!/usr/bin/env python3
"""Source-derived packed pointwise producer lifting into a qualified FP8 consumer.

The registry supplies identities, types, source-witnessed affine layouts and
constant arguments, never producer arithmetic. This intentionally small frontend
copies pure upstream device functions verbatim. The only scheduling target in
v1 is the existing group-128 packed BF16 consumer. Unsupported syntax is rejected.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "source-lift-v1"
CONSUMER_SHA256 = "92cc7848a4983600846f98dddb53ad3e022d07fcccc9c83eda07a9ed44184d67"
FLAGS = ["--cubin", "-arch=sm_90a", "-O3", "-std=c++17", "--expt-relaxed-constexpr"]
IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")
TYPES = {"__nv_bfloat162", "float", "float2", "bool", "int"}
INTRINSICS = set("expf exp2f expm1f logf log2f log1pf sqrtf rsqrtf cbrtf tanhf sinhf coshf sinf cosf tanf erff erfcf fabsf fminf fmaxf fmaf powf __expf __exp2f __logf __log2f __tanhf __sinf __cosf __fdividef __bfloat1622float2 __half22float2 __float22bfloat162_rn __float22half2_rn make_float2".split())
MATH_CONSTANTS = set("M_E M_LOG2E M_LOG10E M_LN2 M_LN10 M_PI M_PI_2 M_PI_4 M_1_PI M_2_PI M_2_SQRTPI M_SQRT2 M_SQRT1_2 CUDART_PI_F CUDART_SQRT_TWO_F CUDART_SQRT_HALF_F".split())
TYPE_CALLS = set("float double int unsigned bool float2 packed_t".split())
LOAD = "input_frag2[i] = *((Input2Type*)(input_line) + lane_id / 2);"
CONSUMER_POLICY = {
 "448.f / ScaleType(amax)": "bindahead_div(448.f, ScaleType(amax))",
 "ScaleType(1.f / scale)": "ScaleType(bindahead_rcp(scale))",
 "ScaleType(input_frag2[i].x) * scale": "bindahead_mul(ScaleType(input_frag2[i].x), scale)",
 "ScaleType(input_frag2[i].y) * scale": "bindahead_mul(ScaleType(input_frag2[i].y), scale)",
}
MATH = r'''
__device__ __forceinline__ float bindahead_div(float a,float b) {
 float r;asm("div.approx.ftz.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b));return r;
}
__device__ __forceinline__ float bindahead_rcp(float a) {
 float r;asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r):"f"(a));return r;
}
__device__ __forceinline__ float bindahead_mul(float a,float b) {
 float r;asm("mul.ftz.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b));return r;
}
'''
HEAD = "#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n#include <type_traits>\n#include <math.h>\n#include <math_constants.h>\n#include <cstdint>\n"

def digest(data):
 return hashlib.sha256(data).hexdigest()

def sha(path):
 return digest(Path(path).read_bytes())

def require(ok, message):
 if not ok:
  raise ValueError(message)

def keys(obj, allowed, required=()):
 require(set(obj) <= set(allowed), "Unknown registration field(s): " + repr(sorted(set(obj)-set(allowed))))
 require(set(obj) >= set(required), "Missing registration fields")

def path_from_root(value):
 p = Path(value)
 return p if p.is_absolute() else ROOT / p

def uncomment(s):
 # Keep offsets identical to the pinned file for source-span receipts.
 return re.sub(r"/\*.*?\*/|//[^\n]*", lambda m: "".join("\n" if c == "\n" else " " for c in m[0]), s, flags=re.S)

def balanced_end(s, start, left="{", right="}"):
 require(s[start] == left, "Missing opening delimiter")
 level = 1
 for i in range(start + 1, len(s)):
  level += (s[i] == left) - (s[i] == right)
  if not level:
   return i + 1
 raise ValueError("Unbalanced pinned source")

def extract_function(text, symbol):
 require(bool(IDENT.fullmatch(symbol)), "Invalid function symbol")
 clean = uncomment(text)
 candidates = []
 for match in re.finditer(r"\b" + re.escape(symbol) + r"\s*\(", clean):
  op = clean.index("(", match.start())
  end_args = balanced_end(clean, op, "(", ")")
  tail = re.match(r"\s*(?:const\s*)?\{", clean[end_args:])
  if not tail:
   continue
  body_start = end_args + tail.end() - 1
  line_start = clean.rfind("\n", 0, match.start()) + 1
  # Device signatures may span several lines. Find their qualifier, then template.
  device = clean.rfind("__device__", 0, match.start())
  require(device >= 0 and "}" not in clean[device:match.start()], "Not a device definition: " + symbol)
  start = clean.rfind("\n", 0, device) + 1
  tmpl = clean.rfind("template", 0, start)
  if tmpl >= 0 and not re.search(r"[;{}]", clean[tmpl:start]):
   start = tmpl
  end = balanced_end(clean, body_start)
  candidates.append((start, end, body_start, op, end_args))
 require(len(candidates) == 1, "Function definition is absent or ambiguous: " + symbol)
 start, end, body_start, op, end_args = candidates[0]
 body = clean[body_start + 1:end - 1]
 require(not re.search(r"\b(?:for|while|do|asm|atomic\w*|__syncthreads|__syncwarp|printf|new|delete|threadIdx|blockIdx|gridDim|blockDim)\b|[\[\]]", body), "Producer helper is not supported pure scalar/packed arithmetic: " + symbol)
 require("*" not in clean[op:end_args], "Pointer-valued producer parameters are unsupported")
 return dict(symbol=symbol, text=text[start:end], body=body,
             first_line=text.count("\n", 0, start)+1, last_line=text.count("\n", 0, end)+1,
             sha256=digest(text[start:end].encode()), signature=clean[start:body_start])

def argument(arg, known, inputs):
 require(set(arg).issubset({"type", "symbol", "template", "bool", "float", "int", "input"}), "Unknown argument key")
 kinds = [x for x in ["type", "symbol", "bool", "float", "int", "input"] if x in arg]
 require(len(kinds) == 1, "Exactly one typed argument required")
 kind = kinds[0]
 value = arg[kind]
 if kind == "type":
  require(value in TYPES, "Unsupported ABI type")
  return value
 if kind == "symbol":
  require(value in known, "Unregistered upstream symbol")
  extra = arg.get("template", [])
  return value + ("<" + ", ".join(argument(x, known, inputs) for x in extra) + ">" if extra else "")
 if kind == "bool":
  require(type(value) is bool, "Boolean argument must be boolean")
  return "true" if value else "false"
 if kind == "int":
  require(type(value) is int and abs(value) < 2**31, "Invalid integer argument")
  return str(value)
 if kind == "float":
  require(type(value) in (float, int) and abs(value) < 1e30, "Finite float argument required")
  return repr(float(value)) + "f"
 require(type(value) is int and 0 <= value < inputs, "Invalid producer input")
 return "v" + str(value)

def verified_source(spec):
 p = path_from_root(spec["path"])
 require(sha(p) == spec["sha256"], "Pinned source changed: " + str(p))
 return p, p.read_text()

def source_closure(reg):
 functions = []
 known = set()
 keys(reg, {"functions", "root", "layout", "source_witnesses"}, {"functions", "root", "layout", "source_witnesses"})
 for spec in reg["functions"]:
  keys(spec, {"path", "sha256", "symbol", "upstream"}, {"path", "sha256", "symbol"})
  path, source = verified_source(spec)
  f = extract_function(source, spec["symbol"])
  require(f["symbol"] not in known, "Duplicate helper identity")
  known.add(f["symbol"])
  f.update(path=str(path), file_sha256=spec["sha256"], upstream=spec.get("upstream"))
  functions.append(f)
 root = reg["root"]
 keys(root, {"symbol", "template", "arguments", "function_parameters"}, {"symbol", "arguments"})
 require(root["symbol"] in known, "Root not in copied upstream closure")
 allowed_bindings = set(root.get("function_parameters", []))
 require(all(IDENT.fullmatch(x) for x in allowed_bindings), "Bad template parameter")
 actual_bindings=set().union(*(set(re.findall(r"\(\s*\*\s*(\w+)\s*\)",f["signature"])) for f in functions))
 require(allowed_bindings == actual_bindings, "Function template parameters must match pinned signatures")
 dependency_map={}
 for f in functions:
  calls = set(re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)\s*(?:<[^;{}()]*>)?\s*\(", f["body"]))
  dependency_map[f["symbol"]] = calls & known
  unknown = calls - known - INTRINSICS - TYPE_CALLS - allowed_bindings - {"if", "constexpr", "return", "static_cast", "reinterpret_cast"}
  require(not unknown, "Unregistered producer dependency in " + f["symbol"] + ": " + repr(sorted(unknown)))
  local_types = set(re.findall(r"typename\s+(\w+)", f["signature"])) | TYPES | TYPE_CALLS
  declared = set(re.findall(r"\b(?:" + "|".join(sorted(local_types)) + r")\s+([A-Za-z_]\w*)", f["body"]))
  identifier_body = re.sub(r"\.\s*[xyzw]\b", "", f["body"])
  identifiers = set(re.findall(r"\b[A-Za-z_]\w*", identifier_body))
  signature_names = set(re.findall(r"\b[A-Za-z_]\w*", f["signature"]))
  unresolved = identifiers - signature_names - declared - known - INTRINSICS - MATH_CONSTANTS - local_types - {"if", "else", "constexpr", "return", "const", "true", "false", "static_cast", "std", "is_same_v", "__half2"}
  require(not unresolved, "Unknown global/value identifier in " + f["symbol"] + ": " + repr(sorted(unresolved)))
 def bound_symbols(arg):
  found={arg["symbol"]} if "symbol" in arg else set()
  for child in arg.get("template",[]):
   found |= bound_symbols(child)
  return found
 for arg in root.get("template",[]):
  dependency_map[root["symbol"]] |= bound_symbols(arg)
 order=[];visiting=set();visited=set()
 def visit(name):
  require(name in known,"Unregistered bound helper symbol: "+name)
  require(name not in visiting,"Recursive producer dependency is unsupported")
  if name in visited:
   return
  visiting.add(name)
  for dep in sorted(dependency_map[name]):
   visit(dep)
  visiting.remove(name);visited.add(name);order.append(name)
 visit(root["symbol"])
 require(visited == known,"Copied helper registry must equal the transitive root closure")
 by_symbol={f["symbol"]:f for f in functions}
 functions=[by_symbol[name] for name in order]
 # Every copied value helper is emitted verbatim. No registration-defined arithmetic.
 keys(reg["layout"], {"fan_in", "kind", "row_stride_widths", "column_offsets_widths", "value_type", "lanes"})
 fan_in = reg["layout"]["fan_in"]
 require(type(fan_in) is int and 1 <= fan_in <= 4, "Unsupported pointwise fan-in")
 require(reg["layout"]["kind"] == "contiguous_row_halves" and reg["layout"]["row_stride_widths"] == fan_in, "Unsupported affine layout")
 require(reg["layout"]["column_offsets_widths"] == list(range(fan_in)), "Inputs must be consecutive equally sized row segments")
 require(reg["layout"]["value_type"] == "__nv_bfloat162" and reg["layout"]["lanes"] == 2, "Only BF16 pairs supported by consumer v1")
 witnesses = []
 for item in reg["source_witnesses"]:
  keys(item, {"path", "sha256", "fragments", "role", "scope_symbol"}, {"path", "sha256", "fragments", "role", "scope_symbol"})
  p, s = verified_source(item)
  clean = uncomment(s)
  scopes=[]
  for match in re.finditer(r"\b" + re.escape(item["scope_symbol"]) + r"\s*\(", clean):
   op=clean.index("(",match.start());end=balanced_end(clean,op,"(",")")
   tail=re.match(r"\s*\{",clean[end:])
   if tail:
    begin=end+tail.end()-1;scopes.append(s[match.start():balanced_end(clean,begin)])
  require(len(scopes)==1,"Ambiguous source witness scope")
  for fragment in item["fragments"]:
   require(scopes[0].count(fragment) == 1, "Missing/nonunique source witness: " + fragment)
  witnesses.append(dict(path=str(p), sha256=item["sha256"], fragments=item["fragments"], role=item["role"], scope_symbol=item["scope_symbol"]))
 require({w["role"] for w in witnesses} >= {"layout", "producer_call", "dispatch"}, "Source call, layout and dispatch witnesses required")
 call = argument({"symbol":root["symbol"], "template":root.get("template", [])}, known, fan_in)
 call += "(" + ", ".join(argument(x, known, fan_in) for x in root["arguments"]) + ")"
 bodies = "\n\n".join(f["text"] for f in functions)
 loads = "\n".join("  const __nv_bfloat162 v%d = *reinterpret_cast<const __nv_bfloat162*>(input + row * %d * k + %d * k + col);" % (i,fan_in,i) for i in range(fan_in))
 lifted = "\nnamespace bindahead_source {\n" + bodies + "\n__device__ __forceinline__ __nv_bfloat162 evaluate(const __nv_bfloat16* input, int k, size_t logical_index) {\n  const size_t row = logical_index / k;\n  const size_t col = logical_index % k;\n" + loads + "\n  return " + call + ";\n}\n}\n"
 receipts = [{k:v for k,v in f.items() if k not in ("text", "body", "signature")} for f in functions]
 return lifted, receipts, witnesses, call

def replace_once(text, before, after):
 require(text.count(before) == 1, "Unsupported consumer source site: " + before)
 return text.replace(before, after)

def emit(reg):
 keys(reg, {"schema", "name", "producer_policy", "producer", "consumer", "development"}, {"schema", "producer_policy", "producer", "consumer"})
 keys(reg["consumer"], {"path", "sha256", "kind"}, {"path", "sha256", "kind"})
 require(reg["schema"] == "bindahead-source-fusion-v1", "Unknown registration schema")
 require(reg["producer_policy"] == {"translation_unit":"precise", "fast_math":False, "fmad":True}, "Unsupported producer math policy")
 require(reg["consumer"]["kind"] == "qualified_bf16_group128_fp8_packed_u32_redux", "Unknown consumer lowering")
 p, consumer = verified_source(reg["consumer"])
 require(reg["consumer"]["sha256"] == CONSUMER_SHA256, "Consumer must be the prequalified generic development intermediate")
 # This fixed schedule is developed on the old provider, not selected per holdout.
 guards = ["int lane_id = threadIdx.x % 32 * 2;", "input_line += 64;", "for (int i = 0; i < 2; i++)", "scales_idx_y * dim_x + scales_idx_x * 128", "warp_idx += gridDim.x * blockDim.x / 32"]
 for guard in guards:
  require(guard in consumer, "Unrecognized consumer schedule: " + guard)
 require(consumer.count(LOAD) == 1, "Consumer must contain exactly one packed load")
 require("input[" not in consumer, "Unrecognized additional consumer input load")
 for before, after in CONSUMER_POLICY.items():
  consumer = replace_once(consumer, before, after)
 consumer = replace_once(consumer, "using InputType=", MATH + "\nusing InputType=")
 lifted, functions, witnesses, call = source_closure(reg["producer"])
 license_notice = "// Producer fragments copied verbatim from pinned upstream files.\n// vLLM Project contributors; SPDX-License-Identifier: Apache-2.0.\n"
 fused = replace_once(consumer, LOAD, "input_frag2[i] = bindahead_source::evaluate(input, dim_x, size_t(input_line - input) + lane_id);")
 fused = replace_once(fused, "using InputType=", "#include <math.h>\n#include <math_constants.h>\n" + license_notice + lifted + "\nusing InputType=")
 fused = replace_once(fused, "bindahead_provider(", "bindahead_provider_fused(")
 materialized = replace_once(consumer, "bindahead_provider(", "bindahead_provider_consumer(")
 producer = HEAD + license_notice + lifted + r'''
extern "C" __global__ void bindahead_provider_producer(__nv_bfloat16* output, const __nv_bfloat16* input, int k, int m) {
  const size_t groups_per_row = k / 128;
  for (size_t group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
       group < groups_per_row * m; group += gridDim.x * blockDim.x / 32) {
    const size_t row = group / groups_per_row;
    const size_t col = (group % groups_per_row) * 128 + (threadIdx.x % 32) * 2;
#pragma unroll
    for (int i=0; i<2; ++i) {
      const size_t logical_index = row * k + col + i * 64;
      *reinterpret_cast<__nv_bfloat162*>(output + logical_index) =
          bindahead_source::evaluate(input, k, logical_index);
    }
  }
}
'''
 receipt = dict(version=VERSION, producer_functions=functions, source_witnesses=witnesses, layout_annotation=reg["producer"]["layout"], layout_evidence_scope="Registered affine layout and math policy are checked against pinned source witnesses; general semantic layout inference is not claimed.",
  instantiated_upstream_call=call, consumer_source=str(p), consumer_source_sha256=reg["consumer"]["sha256"],
  explicit_consumer_policy=CONSUMER_POLICY, producer_policy=reg["producer_policy"],
  predicates=["BF16 contiguous packed producer input and BF16 intermediate", "output width positive and divisible by 128", "row input stride fan_in * output width", "input BF16 pair aligned", "output and scale buffers nonaliasing", "consumer conceptual input index lies within producer input allocation", "blockDim.x=128; common launch grid is externally registered and identical in all arms"],
  numerical_scope="Producer source bodies, local types, explicit casts and typed returns are preserved verbatim. Explicit consumer math is lowered separately. Runtime bit equality remains an empirical qualification obligation; source order alone does not prove all floating-point behavior.",
  scope="Source lifting of registered pure packed pointwise producers into one qualified group-128 consumer; no graph discovery, arbitrary consumer synthesis, new thread-map search, or producer arithmetic registration.")
 return {"generated":fused,"producer":producer,"consumer":materialized}, receipt

def main():
 parser = argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--registration", type=Path, required=True)
 parser.add_argument("--out", type=Path, required=True)
 parser.add_argument("--emit-only", action="store_true")
 args = parser.parse_args()
 reg = json.loads(args.registration.read_text())
 sources, receipt = emit(reg)
 args.out.mkdir(parents=True, exist_ok=False)
 receipt.update(registration=str(args.registration.resolve()),registration_sha256=sha(args.registration),compiler=str(Path(__file__).resolve()),compiler_sha256=sha(__file__),compile_flags=FLAGS,emit_only=args.emit_only,artifacts={})
 entries={"generated":"bindahead_provider_fused","producer":"bindahead_provider_producer","consumer":"bindahead_provider_consumer"}
 # Persist the full effective transformation recipe before invoking the compiler.
 for arm, text in sources.items():
  path=args.out/(arm+".cu");path.write_text(text)
  cubin=path.with_suffix(".cubin")
  receipt["artifacts"][arm]=dict(source=str(path.resolve()),source_sha256=sha(path),entry=entries[arm],command=["nvcc",*FLAGS,str(path.resolve()),"-o",str(cubin.resolve())])
 recipe=args.out/"recipe.json";recipe.write_text(json.dumps(receipt,indent=2)+"\n")
 if not args.emit_only:
  for arm, artifact in receipt["artifacts"].items():
   with (args.out/(arm+".build.log")).open("w") as log:
    subprocess.run(artifact["command"],stdout=log,stderr=subprocess.STDOUT,check=True)
   cubin=Path(artifact["source"]).with_suffix(".cubin")
   artifact.update(cubin=str(cubin),cubin_sha256=sha(cubin))
  recipe.write_text(json.dumps(receipt,indent=2)+"\n")
 print(json.dumps({"recipe":str(recipe),"sources":len(sources),"emit_only":args.emit_only}))

if __name__ == "__main__":
 main()
