// Offline pipeline cost: STFT + inference + inverse STFT per 10 ms frame, 5,000 frames of noise.
import { spawnSync } from "node:child_process";
import fs from "node:fs";

const exe = "runtime/target/release/denoise-rt.exe";
const run = spawnSync(exe, ["bench", "--model", "artifacts/model.onnx"], { encoding: "utf8" });
if (run.status !== 0) {
  process.stderr.write(`bench failed: ${run.stderr || run.error}\n`);
  process.exit(1);
}
const field = (label) => {
  const match = run.stdout.match(new RegExp(`${label}\\s+([0-9.]+)`));
  if (!match) throw new Error(`no "${label}" in bench output:\n${run.stdout}`);
  return Number(match[1]);
};
console.log(
  JSON.stringify({
    frame_us_p50: Math.round(field("median per frame")),
    frame_us_p99: Math.round(field("p99 per frame")),
    resident_mb: field("resident memory"),
    binary_bytes: fs.statSync(exe).size,
  }),
);
