import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { connect, createServer } from "node:net";
import test from "node:test";
import { fileURLToPath } from "node:url";

const SERVER = fileURLToPath(new URL("../tools/mobile-dev-server.js", import.meta.url));

async function freePort() {
  const probe = createServer().listen(0, "127.0.0.1");
  await once(probe, "listening");
  const { port } = probe.address();
  probe.close();
  await once(probe, "close");
  return port;
}

// fetch() cannot send these targets.
async function statusLine(port, target) {
  const socket = connect(port, "127.0.0.1");
  socket.setEncoding("utf8");
  socket.write(`GET ${target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n`);
  let answer = "";
  for await (const chunk of socket) answer += chunk;
  return answer.split("\r\n")[0];
}

test("the dev server answers a malformed target and keeps running", { timeout: 30_000 }, async (t) => {
  const port = await freePort();
  const child = spawn(process.execPath, [SERVER, String(port)], { stdio: ["ignore", "pipe", "ignore"] });
  t.after(() => child.kill());
  await once(child.stdout, "data");
  assert.match(await statusLine(port, "//"), / 400 /);
  assert.match(await statusLine(port, "/find"), / 200 /);
  assert.equal(child.exitCode, null);
});
