// Live run, USB microphone to the Voicemeeter virtual input, 30 s.
// Reads the 5 s status lines and drops the first one, which holds the start-up fill.
import { spawnSync } from "node:child_process";

const run = spawnSync(
  process.env.DENOISE_EXE ?? "runtime/target/release/denoise-rt.exe",
  ["run", "--model", "artifacts/model.onnx", "--seconds", "30"],
  { encoding: "utf8" },
);
if (run.status !== 0) {
  process.stderr.write(`run failed: ${run.stderr || run.error}\n`);
  process.exit(1);
}
const pattern =
  /frames (\d+) \| avg ([0-9.]+) ms, worst ([0-9.]+) ms \| latency ([0-9.]+) ms \| underruns (\d+) \| overruns (\d+) samples \| device xruns (\d+)/;
const lines = run.stdout
  .split("\n")
  .map((line) => line.match(pattern))
  .filter((match) => match && Number(match[1]) >= 400)
  .map((match) => match.slice(1).map(Number));
const steady = lines.slice(1);
if (steady.length < 4) throw new Error(`expected at least 5 status lines, got:\n${run.stdout}`);
const median = (values) => values.toSorted((a, b) => a - b)[Math.floor(values.length / 2)];
const first = lines[0];
const last = steady.at(-1);
console.log(
  JSON.stringify({
    latency_us: Math.round(median(steady.map((line) => line[3])) * 1000),
    frame_us_avg: Math.round(median(steady.map((line) => line[1])) * 1000),
    frame_us_worst: Math.round(Math.max(...steady.map((line) => line[2])) * 1000),
    // Glitches after start-up: the counters are totals, so subtract the first interval.
    underruns: last[4] - first[4],
    overrun_samples: last[5] - first[5],
    device_xruns: last[6] - first[6],
  }),
);
