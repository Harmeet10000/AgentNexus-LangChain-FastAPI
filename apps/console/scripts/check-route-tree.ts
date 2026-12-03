import { readFileSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";

const generatedPath = new URL("../src/routeTree.gen.ts", import.meta.url);
const before = readFileSync(generatedPath, "utf8");
const result = spawnSync("bun", ["--bun", "vite", "build"], {
  cwd: new URL("..", import.meta.url),
  stdio: "inherit",
});
const after = readFileSync(generatedPath, "utf8");

if (result.error) throw result.error;
if (result.status !== 0) process.exit(result.status ?? 1);
if (before !== after) {
  writeFileSync(generatedPath, before);
  process.stderr.write(
    "Generated route tree is stale. Run `bun --bun vite build` and review src/routeTree.gen.ts.\n",
  );
  process.exit(1);
}
