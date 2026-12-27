// Check stop evidence across client/server version boundaries without a live controller.
// Created on 2026-12-19
// @author: https://github.com/Linmoqian
import assert from "node:assert/strict";
import test from "node:test";
import { apiPost } from "../frontend/src/api.js";

const allReset = {
  ok: true, mode: "IDLE", estop: true, reset_ids: [1, 2, 3, 4, 5, 6, 7],
  unconfirmed_ids: [], unsafe_ids: [], mechanical_stop_verified: false,
};
const single = { ok: true, can_id: 6, motor_mode: "RESET", faults: [], mechanical_stop_verified: false };

function respond(t, data, status = 200) {
  t.mock.method(globalThis, "fetch", async () => new Response(JSON.stringify(data), { status }));
}

for (const [url, body] of [["/api/estop"], ["/api/disable"], ["/api/mode", { mode: "IDLE" }],
                           ["/api/joints/6/disable"], ["/api/joints/6/disable?clear_fault=true"]]) {
  test("reject incomplete legacy response " + url, async (t) => {
    respond(t, { ok: true, mode: "IDLE", estop: true });
    await assert.rejects(apiPost(url, body), /未确认/);
  });
}

for (const [name, change] of [
  ["repeated J6", { reset_ids: [1, 2, 3, 4, 5, 6, 6] }],
  ["missing J6", { unconfirmed_ids: [6] }],
  ["fault", { unsafe_ids: [3] }],
  ["latch missing", { estop: false }],
  ["stale mode", { mode: "MIT_JOINT" }],
  ["false motion proof", { mechanical_stop_verified: true }],
]) {
  test("reject contradictory evidence " + name, async (t) => {
    respond(t, { ...allReset, ...change });
    await assert.rejects(apiPost("/api/estop"), /未确认/);
  });
}

test("maintain axis identity before zeroing", async (t) => {
  respond(t, { ...single, can_id: 5 });
  await assert.rejects(apiPost("/api/joints/6/disable"), /未确认/);
});

test("keep exact backend diagnostic on 409", async (t) => {
  respond(t, { detail: "J6 RESET 未确认" }, 409);
  await assert.rejects(apiPost("/api/estop"), /J6 RESET 未确认/);
});

test("accept complete stop feedback", async (t) => {
  respond(t, allReset);
  assert.deepEqual(await apiPost("/api/estop"), allReset);
  assert.deepEqual(await apiPost("/api/disable"), allReset);
});

test("accept matching single response", async (t) => {
  respond(t, single);
  assert.deepEqual(await apiPost("/api/joints/6/disable"), single);
});

test("mode changes use their existing response contract", async (t) => {
  respond(t, { ok: true });
  assert.deepEqual(await apiPost("/api/mode", { mode: "GRAVITY_COMP" }), { ok: true });
});
