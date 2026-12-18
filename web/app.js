import init, { Monitor } from './camilla_web.js'
import {
  createIcons, AudioLines, ShieldCheck, CircleHelp, Settings, ScanFace, Video, Pause, Play,
  Download, Layers, Grid3x3, Scan, Maximize, HeartPulse, Wind, Signal, Clock3, RotateCcw, X,
} from 'lucide'
import { canvas, width, height, pixels, rectangle, demoFace, createDetector, drawVideo } from './vision.js'
import { drawImage, drawWaves, updateLegend, colors } from './render.js'

const $ = id => document.getElementById(id)
const icons = { AudioLines, ShieldCheck, CircleHelp, Settings, ScanFace, Video, Pause, Play,
  Download, Layers, Grid3x3, Scan, Maximize, HeartPulse, Wind, Signal, Clock3, RotateCcw, X }
const format = (value, digits = 1) => value == null ? '—' : value.toFixed(digits)
const settings = { side: 8, chrom: false, grid: false, layer: 'pulse', opacity: 0.52, amplitudeMax: null }
const frame = canvas()
const portrait = new Image()
portrait.src = './phantom.webp'
let monitor
let source = 'demo'
let band = 'pulse'
let running = false
let session
let box, drag, data
let groups = []
let elapsed = 0
let tickAt = 0
let analyzedAt = 0
let lastSample = 0
let lastFrame = 0
let demoIndex = 0
let videoTime = 0
let snapshotTime = 0
let selecting = false
let noticeTimer

function notice(message = '', temporary = false) {
  clearTimeout(noticeTimer)
  $('notice').hidden = !message
  $('notice').textContent = message
  if (temporary) noticeTimer = setTimeout(() => notice(), 3500)
}

function hint(message = '') {
  $('hint').hidden = !message
  $('hint').textContent = message
}

function toggle(group, value) {
  for (const button of $(group).children) {
    button.setAttribute('aria-pressed', (button.dataset.source ?? button.dataset.band) === value)
  }
}

function defaultGroups() {
  const n = settings.side
  const face = source === 'demo' || $('target').value === 'face'
  groups = [[0.49, 0.2], [0.24, 0.58], [0.76, 0.58]].map(([x, y], id) => {
    const col = Math.floor(x * n)
    const row = Math.floor(y * n)
    const short = face ? ['额头', '左颊', '右颊'][id] : `R${row+1}C${col+1}`
    return {id, cells: [row * n + col], short, name: face ? `${short} · R${row+1}C${col+1}` : short}
  })
  rows()
}

function rows() {
  $('count').textContent = `${groups.length} / 4`
  $('channels').innerHTML = groups.map(({id, name}) => `
    <tr>
      <td><span class="channel" style="--channel:${colors[id]}">CH-${id + 1}</span></td>
      <td>${name}</td>
      <td>—</td><td>—</td><td>—</td><td>—</td><td>—</td>
      <td><button class="icon" data-id="${id}" aria-label="移除 CH-${id + 1}"><i data-lucide="x"></i></button></td>
    </tr>`).join('') || '<tr><td class="empty" colspan="8">点击画面添加分区，或重置为默认分区</td></tr>'
  createIcons({icons})
}

function display() {
  $('bpm').textContent = format(data?.bpm)
  $('rpm').textContent = format(data?.rpm, 0)
  $('snr').textContent = format(data?.snr)
  const fps = data?.fps
  $('sampling').textContent = `${settings.chrom ? 'CHROM' : 'POS'} · ${format(fps || null, Number.isInteger(fps) ? 0 : 1)} FPS`
  $('export').disabled = !data?.channels.some(channel => channel.pulse.length)
  groups.forEach((_, i) => {
    const m = data?.channels[i]?.metrics
    const values = [format(m?.bpm), format(m?.amplitude), format(m?.snr), format(m?.plv, 2), format(m?.lag)]
    values.forEach((text, k) => { $('channels').rows[i].cells[k + 2].textContent = text })
  })
  const waiting = data?.status === '正在采集心搏信号'
  let message = data?.status
  if (waiting) message = `心搏预热 ${Math.floor(data.seconds)} / 8 秒`
  if (data?.bpm && data.seconds < 20) message = `呼吸预热 ${Math.floor(data.seconds)} / 20 秒`
  if (data?.bpm && data.seconds >= 20 && data.rpm == null) message = '呼吸节律不明确'
  const label = source === 'demo' ? '模拟信号 · 左颊幅度周期变化' : '摄像头'
  $('capture').textContent = label + (message ? ` · ${message}` : '')
  render()
}

// Play one second behind capture so both views use measured samples
// between analyses and stay clear of the filter's right edge.
function sampleOffset() {
  const age = source === 'demo' ? elapsed * 0.03 - demoIndex : (videoTime - snapshotTime) * 30
  return Math.max(0, 30 - age)
}

function paint() {
  drawImage(frame.canvas, box, groups, data, settings, drag, sampleOffset())
}

function render() {
  paint()
  plot()
}

function plot() {
  drawWaves(data, groups, band, +$('duration').value, sampleOffset())
}

function analyze() {
  data = JSON.parse(monitor.snapshot(JSON.stringify(groups.map(g => g.cells))))
  analyzedAt = performance.now()
  snapshotTime = videoTime
  if (!data.seconds && settings.amplitudeMax != null) {
    settings.amplitudeMax = null
    updateLegend(settings)
  }
  if (data.bpm && settings.amplitudeMax == null) {
    // Set the AC/DC scale once per acquisition, with headroom for later changes.
    const values = data.cells.filter(c => c.pulse).map(c => c.amplitude).sort((a, b) => a - b)
    const p90 = values[Math.floor((values.length - 1) * 0.9)]
    settings.amplitudeMax = Math.min(80, Math.ceil(1.5 * p90))
    updateLegend(settings)
  }
  display()
}

function resetSignals() {
  monitor.clear()
  lastSample = 0
  videoTime = snapshotTime = 0
  data = null
  settings.amplitudeMax = null
  updateLegend(settings)
  display()
}

function setRunning(active, label) {
  running = active
  tickAt = performance.now()
  $('state').textContent = label
  $('state').classList.toggle('idle', !active)
  $('pause').disabled = !active && label !== '已暂停'
  $('pause').innerHTML = active
    ? '<i data-lucide="pause"></i><span>暂停</span>'
    : '<i data-lucide="play"></i><span>继续</span>'
  $('pause').setAttribute('aria-label', active ? '暂停监测' : '继续监测')
  createIcons({icons})
}

function stopCamera() {
  session?.abort()
  session = null
}

function fallback(message) {
  start('demo')
  notice(message)
}

function cameraFrame(video, detector, time) {
  lastFrame = performance.now()
  drawVideo(frame, video)
  if (detector) box = detector.detect(frame.canvas, time)
  // A discontinuous tracking jump can replace the entire sampled surface.
  if (lastSample && box?.motion > 0.25) resetSignals()
  if (!box || selecting) {
    if (lastSample) resetSignals()
    hint(selecting ? '拖动画面框选监测区域' : `请将${$('target').value === 'face' ? '面部' : '手掌'}移入画面`)
  } else {
    const image = pixels(frame.canvas, box, settings.side)
    if (monitor.camera(time, image.data, image.width, box.motion)) {
      videoTime = time
      lastSample = lastFrame
      hint()
      if (!data || lastFrame - analyzedAt >= 220) {
        analyze()
        return
      }
    } else {
      if (lastSample) resetSignals()
      hint('请调整光线或监测区域')
    }
  }
  paint()
}

async function camera() {
  session = new AbortController()
  const {signal} = session
  const kind = $('target').value
  const video = document.createElement('video')
  video.muted = true
  video.playsInline = true
  if (!navigator.mediaDevices?.getUserMedia || !video.requestVideoFrameCallback) {
    fallback('摄像头需要 HTTPS 或本机地址，以及支持视频帧回调的浏览器。已切换至数字体模。')
    return
  }
  let detector
  let callback
  let previousTime = -1
  hint('等待摄像头授权')
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: {facingMode: 'user', width: 1280, height: 720, frameRate: 30},
    })
    const release = () => {
      video.cancelVideoFrameCallback(callback)
      stream.getTracks().forEach(t => t.stop())
      video.srcObject = null
      detector?.close()
    }
    if (signal.aborted) return release()
    signal.addEventListener('abort', release, {once: true})
    stream.getVideoTracks()[0].addEventListener('ended', () => {
      if (!signal.aborted) fallback('摄像头连接已断开，已切换至数字体模。')
    }, {signal})
    video.srcObject = stream
    await video.play()
    if (signal.aborted) return
    if (kind !== 'custom') {
      hint('正在加载定位模型')
      try {
        detector = await createDetector(kind)
      } catch (error) {
        if (signal.aborted) return
        console.warn(error)
        $('target').value = 'custom'
        box = null
        defaultGroups()
        notice('定位模型加载失败，可在画面上手动框选区域。')
      }
      if (signal.aborted) return detector?.close()
    }
    selecting = !detector && !box
    $('draw').hidden = !!detector || selecting
    setRunning(true, '运行中')
    lastFrame = performance.now()
    const next = (_, {mediaTime}) => {
      if (signal.aborted) return
      try {
        if (mediaTime > previousTime) {
          cameraFrame(video, detector, mediaTime)
          previousTime = mediaTime
        }
        callback = video.requestVideoFrameCallback(next)
      } catch (error) {
        console.error(error)
        fallback('处理视频帧失败，已切换至数字体模。')
      }
    }
    callback = video.requestVideoFrameCallback(next)
  } catch (error) {
    if (signal.aborted) return
    const reason = error.name === 'NotAllowedError' ? '未获得摄像头权限' : '摄像头不可用'
    fallback(`${reason}，已切换至数字体模。`)
  }
}

function start(next, resetGroups = true, paused = false) {
  stopCamera()
  notice()
  hint()
  source = next
  toggle('sources', source)
  $('target').hidden = source === 'demo'
  $('draw').hidden = true
  elapsed = demoIndex = 0
  box = drag = null
  selecting = false
  frame.clearRect(0, 0, width, height)
  monitor?.free()
  monitor = new Monitor(settings.side, settings.chrom)
  if (resetGroups) defaultGroups()
  resetSignals()
  if (source === 'demo') {
    box = demoFace()
    frame.drawImage(portrait, 0, 0, width, height)
    const image = pixels(frame.canvas, box, settings.side)
    monitor.demo(image.data, image.width)
    setRunning(!paused, paused ? '已暂停' : '运行中')
    analyze()
  } else if (paused) {
    setRunning(false, '已暂停')
    hint('继续监测以启动摄像头')
  } else {
    setRunning(false, '连接中')
    camera()
  }
}

function pause() {
  if (running) {
    stopCamera()
    setRunning(false, '已暂停')
    plot()
  } else if (source === 'demo') {
    setRunning(true, '运行中')
  } else {
    resetSignals()
    setRunning(false, '连接中')
    camera()
  }
}

function animate(now) {
  if (running) {
    elapsed += Math.max(0, Math.min(now - tickAt, 1000))
    tickAt = now
    if (source === 'demo') {
      const count = Math.floor(elapsed * 0.03) - demoIndex
      if (count >= 7) {
        monitor.advance(count)
        demoIndex += count
        analyze()
      } else if (settings.layer === 'pulse') {
        paint()
      }
    } else if (now - lastFrame > 250) {
      if (lastSample) resetSignals()
      hint('等待摄像头画面')
    }
    plot()
  }
  const clock = new Date(elapsed).toISOString().slice(11, 19)
  if ($('clock').textContent !== clock) $('clock').textContent = clock
  requestAnimationFrame(animate)
}

function point(event) {
  const rect = $('image').getBoundingClientRect()
  return {
    x: Math.max(0, Math.min(width, (event.clientX - rect.left) * width / rect.width)),
    y: Math.max(0, Math.min(height, (event.clientY - rect.top) * height / rect.height)),
  }
}

function addRegion(area) {
  const n = settings.side
  const cell = (v, start, size) => Math.min(n - 1, Math.max(0, Math.floor((v - start) * n / size)))
  const c0 = cell(area.x, box.x, box.w)
  const r0 = cell(area.y, box.y, box.h)
  const c1 = cell(area.x + area.w, box.x, box.w)
  const r1 = cell(area.y + area.h, box.y, box.h)
  const cells = []
  for (let r = r0; r <= r1; r++) {
    for (let c = c0; c <= c1; c++) cells.push(r * n + c)
  }
  if (groups.some(g => g.cells.join() === cells.join())) return notice('该分区已在监测中。', true)
  if (groups.length === 4) return notice('最多同时监测 4 个分区，请先移除一个通道。', true)
  const id = colors.findIndex((_, i) => !groups.some(g => g.id === i))
  const code = `R${r0+1}C${c0+1}`
  const short = cells.length === 1 ? code : `${cells.length} 格`
  const name = cells.length === 1 ? code : `${code} – R${r1+1}C${c1+1}`
  groups.push({id, short, name, cells})
  groups.sort((a, b) => a.id - b.id)
  rows()
  analyze()
}

function selectionEvents() {
  const image = $('image')
  let origin
  image.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0) return
    const p = point(event)
    if (!selecting && (!box || p.x < box.x || p.y < box.y || p.x > box.x + box.w || p.y > box.y + box.h)) return
    image.setPointerCapture(event.pointerId)
    origin = p
    drag = {...origin, w: 0, h: 0}
  }
  image.onpointermove = event => {
    if (!drag || !event.isPrimary) return
    const p = point(event)
    drag = {x: Math.min(origin.x, p.x), y: Math.min(origin.y, p.y),
      w: Math.abs(p.x - origin.x), h: Math.abs(p.y - origin.y)}
    render()
  }
  image.onpointerup = event => {
    if (!drag || !event.isPrimary) return
    const area = drag
    drag = null
    if (selecting) {
      if (Math.min(area.w, area.h) < 48) {
        notice('请框选更大的区域。', true)
      } else {
        box = rectangle(area.x, area.y, area.w, area.h)
        selecting = false
        $('draw').hidden = false
        hint()
        resetSignals()
      }
    } else if (box) {
      addRegion(area)
    }
    render()
  }
  image.onpointercancel = () => { drag = null; render() }
  $('draw').onclick = () => {
    box = null
    selecting = true
    $('draw').hidden = true
    hint('拖动画面框选监测区域')
    resetSignals()
  }
}

function exportCsv() {
  const rows = ['source,algorithm,grid,channel,cells,time_s,pulse,resp,slow,bpm,ac_dc_permille,snr_db,plv,lag_ms,global_bpm,global_rpm,global_snr_db']
  groups.forEach(({id, cells}, i) => {
    const {pulse, resp, slow, metrics: m} = data.channels[i]
    const n = settings.side
    const codes = cells.map(k => `R${Math.floor(k/n)+1}C${k%n+1}`).join(' ')
    pulse.forEach((value, j) => {
      const t = ((j + 1 - pulse.length) / 30).toFixed(4)
      rows.push([source, settings.chrom ? 'CHROM' : 'POS', n, `CH-${id+1}`, codes, t, value, resp[j], slow[j],
        m.bpm, m.amplitude, m.snr, m.plv, m.lag, data.bpm, data.rpm, data.snr].join(','))
    })
  })
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([rows.join('\r\n')], {type: 'text/csv'}))
  link.download = `Camilla-${source}-${Date.now()}.csv`
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

function controls() {
  $('sources').onclick = e => {
    const value = e.target.closest('button')?.dataset.source
    if (value && source !== value) start(value)
  }
  $('target').onchange = () => start('camera', true, !running && !session)
  $('pause').onclick = pause
  $('export').onclick = exportCsv
  $('help').onclick = () => $('guide').showModal()
  $('settings').onclick = () => {
    $('size').value = settings.side
    $('algorithm').value = settings.chrom ? 'chrom' : 'pos'
    $('opacity').value = settings.opacity * 100
    $('config').returnValue = ''
    $('config').showModal()
  }
  $('config').onclose = () => {
    if ($('config').returnValue !== 'apply') return
    const side = +$('size').value
    const chrom = $('algorithm').value === 'chrom'
    settings.opacity = +$('opacity').value / 100
    if (side !== settings.side || chrom !== settings.chrom) {
      const resize = side !== settings.side
      Object.assign(settings, {side, chrom})
      start(source, resize, !running && !session)
    } else render()
  }
  $('grid').onclick = () => {
    settings.grid = !settings.grid
    $('grid').setAttribute('aria-pressed', settings.grid)
    render()
  }
  $('layer').onchange = () => {
    settings.layer = $('layer').value
    updateLegend(settings)
    render()
  }
  $('bands').onclick = e => {
    const value = e.target.closest('button')?.dataset.band
    if (!value) return
    band = value
    toggle('bands', band)
    $('range').textContent = {pulse:'0.70 – 3.20 Hz', resp:'0.15 – 0.45 Hz', slow:'0.05 – 0.15 Hz · 探索性'}[band]
    plot()
  }
  $('duration').onchange = plot
  $('channels').onclick = e => {
    const button = e.target.closest('button')
    if (!button) return
    groups = groups.filter(g => g.id !== +button.dataset.id)
    rows()
    analyze()
  }
  $('reset').onclick = () => { defaultGroups(); analyze() }
  $('expand').onclick = () => $('stage').classList.toggle('large')
  window.addEventListener('keydown', e => { if (e.key === 'Escape') $('stage').classList.remove('large') })
  window.addEventListener('resize', render)
  window.addEventListener('pagehide', () => {
    stopCamera()
    if (source === 'camera') setRunning(false, '已暂停')
  })
  selectionEvents()
}

try {
  createIcons({icons})
  await Promise.all([init(), portrait.decode(), document.fonts.load('600 14px Inter')])
  start('demo')
  controls()
  requestAnimationFrame(animate)
} catch (error) {
  console.error(error)
  notice('初始化失败，请通过静态服务器打开完整的 dist 目录。')
}
