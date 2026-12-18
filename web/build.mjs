import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { build } from 'esbuild'

const run = (cmd, args) => execFileSync(cmd, args, { stdio: 'inherit' })
const target = 'wasm32-unknown-unknown'
// Keep local toolchain and dependency paths out of public WASM panic messages.
const remap = [homedir(), process.env.CARGO_HOME, process.env.RUSTUP_HOME]
  .filter(Boolean).map(path => `--remap-path-prefix=${path}=.`)
run('cargo', ['build', '--locked', '--release', '--target', target,
  '--config', `target.${target}.rustflags=${JSON.stringify(remap)}`])
const localTool = 'target/tools/bin/wasm-bindgen'
run(existsSync(localTool) ? localTool : 'wasm-bindgen', [
  `target/${target}/release/camilla_web.wasm`, '--target', 'web', '--no-typescript', '--out-dir', 'dist',
])

const vision = 'node_modules/@mediapipe/tasks-vision'
const inter = 'node_modules/@fontsource-variable/inter'
await mkdir('dist/vision', { recursive: true })
for (const file of ['index.html', 'style.css', 'phantom.webp']) {
  await copyFile(file, `dist/${file}`)
}
await copyFile(`${inter}/files/inter-latin-wght-normal.woff2`, 'dist/inter.woff2')
await copyFile(`${inter}/LICENSE`, 'dist/Inter-LICENSE.txt')
await copyFile('node_modules/lucide/LICENSE', 'dist/Lucide-LICENSE.txt')
await copyFile(`${vision}/vision_bundle.mjs`, 'dist/vision.mjs')
for (const file of ['LICENSE', 'NOTICE', 'wasm/vision_wasm_internal.js', 'wasm/vision_wasm_internal.wasm']) {
  await copyFile(`${vision}/${file}`, `dist/vision/${file.split('/').pop()}`)
}

async function model(name, digest) {
  const file = `${name}_landmarker.task`
  const destination = `dist/vision/${file}`
  const sources = [destination, `../assets/models/${file}`, `${homedir()}/.cache/camilla/models/${file}`]
  const valid = data => createHash('sha256').update(data).digest('hex') === digest
  for (const path of sources) {
    if (existsSync(path) && valid(await readFile(path))) {
      if (path !== destination) await copyFile(path, destination)
      return
    }
  }
  const url = `https://storage.googleapis.com/mediapipe-models/${name}_landmarker/${name}_landmarker/float16/1/${file}`
  const response = await fetch(url)
  if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`)
  const data = new Uint8Array(await response.arrayBuffer())
  if (!valid(data)) throw new Error(`${file} 校验失败`)
  await writeFile(destination, data)
}

await model('face', '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff')
await model('hand', 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1')
await build({
  entryPoints: ['app.js'],
  bundle: true,
  format: 'esm',
  minify: true,
  outfile: 'dist/app.js',
  external: ['./camilla_web.js', './vision.mjs'],
})
