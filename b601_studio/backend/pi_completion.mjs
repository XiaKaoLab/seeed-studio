// Pi AI OpenAI-compatible streaming adapter. Created on 2026-12-25, updated 2026-12-25.
import { pathToFileURL } from "node:url";
import { join } from "node:path";

const root = process.env.B601_PI_AI_DIR || join(process.env.APPDATA || "", "npm", "node_modules",
  "@earendil-works", "pi-coding-agent", "node_modules", "@earendil-works", "pi-ai");
const load = file => import(pathToFileURL(join(root, "dist", file)).href);
const {normalizeContext} = await load("utils/transcript.js");
const {streamSimple} = await load("api/openai-completions.js");
let input = "";
process.stdin.setEncoding("utf8");
for await (const chunk of process.stdin) input += chunk;
const {base, id, key, system, text, tokens, image} = JSON.parse(input);
const model = {
  id, name:id, provider:"studio", baseUrl:base, api:"openai-completions",
  input:image?["text","image"]:["text"], reasoning:false, contextWindow:4096, maxTokens:1024,
  cost:{input:0,output:0,cacheRead:0,cacheWrite:0},
  compat:{supportsDeveloperRole:false, supportsStore:false, maxTokensField:"max_tokens"},
};
const content = image ? [{type:"image",mimeType:"image/jpeg",data:image},{type:"text",text}] : text;
const context = normalizeContext({systemPrompt:system, messages:[{role:"user",content,timestamp:Date.now()}]});
const result = await streamSimple(model,context,{
  apiKey:key || "local",maxTokens:tokens,signal:AbortSignal.timeout(110000),maxRetries:0,
}).result();
if (["error","aborted"].includes(result.stopReason)) process.exitCode = 2;
else process.stdout.write(JSON.stringify({
  answer:result.content.filter(part=>part.type==="text").map(part=>part.text).join("").trim(),
  truncated:result.stopReason==="length",model:id,
}));
