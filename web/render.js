import { width, height } from './vision.js'

export const colors = ['#7355ec', '#00a995', '#ef8841', '#4486ef']
const layers = {
  pulse: ['相对脉动', -1, 1],
  lag: ['相位 (ms)', -50, 50],
  snr: ['信噪比 (dB)', -5, 25],
  off: ['原始画面', null, null],
}
const palette = ['#6040eb', '#396afe', '#22c6f1', '#27e4ae', '#ffdf48', '#ff9343', '#fb4e56']
const bipolar = ['#2843db', '#008eea', '#58d6ed', '#f4f4fa', '#ffbc68', '#ff633f', '#db124b']

function colorRamp(colors) {
  const ctx = document.createElement('canvas').getContext('2d')
  const gradient = ctx.createLinearGradient(0, 0, 256, 0)
  colors.forEach((color, i) => gradient.addColorStop(i / (colors.length - 1), color))
  ctx.fillStyle = gradient
  ctx.fillRect(0, 0, 256, 1)
  const pixels = ctx.getImageData(0, 0, 256, 1).data
  return Array.from({length: 256}, (_, i) => `rgb(${pixels.slice(i * 4, i * 4 + 3)})`)
}

const thermalRamp = colorRamp(palette)
const pulseRamp = colorRamp(bipolar)

function scaleFor({layer, amplitudeMax}) {
  return layer === 'amplitude' ? ['AC/DC (‰)', 0, amplitudeMax] : layers[layer]
}

export function updateLegend(settings) {
  const [name, min, max] = scaleFor(settings)
  const colors = settings.layer === 'pulse' ? bipolar : palette
  document.getElementById('legend-name').textContent = name
  document.getElementById('min').textContent = max == null ? '' : min
  document.getElementById('max').textContent = max == null ? '' : max
  const scale = document.getElementById('scale')
  scale.hidden = max == null
  scale.style.background = `linear-gradient(90deg, ${colors.join(',')})`
}

function pulseAt(samples, offset) {
  const index = samples.length - 1 - offset
  const left = Math.floor(index)
  const right = Math.ceil(index)
  return samples[left] + (samples[right] - samples[left]) * (index - left)
}

const image = document.getElementById('image').getContext('2d')
const chart = document.getElementById('chart').getContext('2d')

function markerY(used, x, cy) {
  const preferred = Math.round(Math.max(95, Math.min(height - 98, cy + (cy < 290 ? -55 : 48))))
  const occupied = used.filter(p => p.x === x).map(p => p.y)
  // The nearest free position is either the preferred one or next to a label.
  const candidates = [preferred, ...occupied.flatMap(y => [y - 53, y + 53])]
  return candidates
    .filter(y => y >= 95 && y <= height - 98 && occupied.every(t => Math.abs(t - y) >= 53))
    .sort((a, b) => Math.abs(a - preferred) - Math.abs(b - preferred))[0]
}

function marker(x, y, tagX, tagY, group) {
  const color = colors[group.id]
  image.beginPath()
  image.moveTo(x, y)
  image.lineTo(x + Math.sign(tagX - x) * Math.abs(y - tagY), tagY)
  image.lineTo(tagX, tagY)
  image.strokeStyle = 'white'
  image.lineWidth = 3
  image.stroke()
  image.beginPath()
  image.arc(x, y, 10, 0, Math.PI * 2)
  image.fillStyle = color
  image.fill()
  image.lineWidth = 4
  image.stroke()
  image.beginPath()
  image.roundRect(tagX - 56, tagY - 24, 112, 48, 13)
  image.fillStyle = '#fffffff5'
  image.fill()
  image.beginPath()
  image.arc(tagX - 34, tagY, 7, 0, Math.PI * 2)
  image.fillStyle = color
  image.fill()
  image.font = '650 23px Inter, sans-serif'
  image.fillStyle = '#242638'
  image.fillText(`CH-${group.id + 1}`, tagX - 17, tagY + 8)
}

export function drawImage(frame, box, groups, data, settings, drag, offset) {
  image.clearRect(0, 0, width, height)
  image.drawImage(frame, 0, 0)
  if (box) {
    const {x, y, w, h, mask} = box
    const {layer, grid, side, opacity} = settings
    const [, lo, hi] = scaleFor(settings)
    const ramp = layer === 'pulse' ? pulseRamp : thermalRamp
    const cw = w / side
    const ch = h / side
    image.save()
    image.clip(mask, 'evenodd')
    if (hi != null) {
      image.globalAlpha = opacity
      for (const [i, cell] of (data?.cells ?? []).entries()) {
        if ((layer === 'pulse' || layer === 'amplitude') && !cell.pulse) continue
        const v = layer === 'pulse' ? pulseAt(cell.pulse, offset) : cell[layer]
        if (v == null) continue
        const pos = Math.round(Math.max(0, Math.min(1, (v - lo) / (hi - lo))) * 255)
        image.fillStyle = ramp[pos]
        image.fillRect(x + i % side * cw, y + Math.floor(i / side) * ch, cw, ch)
      }
    }
    image.restore()
    image.save()
    if (!grid) image.clip(mask, 'evenodd')
    if (grid || (layer !== 'off' && data?.cells.length)) {
      image.strokeStyle = grid ? '#ffffffc9' : '#ffffff70'
      image.lineWidth = grid ? 2.2 : 1.4
      image.beginPath()
      for (let i = 0; i <= side; i++) {
        image.moveTo(x + i * cw, y)
        image.lineTo(x + i * cw, y + h)
        image.moveTo(x, y + i * ch)
        image.lineTo(x + w, y + i * ch)
      }
      image.stroke()
    }
    image.restore()
    image.lineWidth = 4
    image.strokeStyle = '#ffffffde'
    for (const dx of [0, 1]) {
      for (const dy of [0, 1]) {
        const px = x + dx * w
        const py = y + dy * h
        image.beginPath()
        image.moveTo(px + (dx ? -24 : 24), py)
        image.lineTo(px, py)
        image.lineTo(px, py + (dy ? -24 : 24))
        image.stroke()
      }
    }
    const used = []
    for (const group of groups) {
      const cols = group.cells.map(i => i % side)
      const rows = group.cells.map(i => Math.floor(i / side))
      const left = x + cw * Math.min(...cols)
      const top = y + ch * Math.min(...rows)
      const tw = cw * (1 + Math.max(...cols) - Math.min(...cols))
      const th = ch * (1 + Math.max(...rows) - Math.min(...rows))
      if (grid || group.cells.length > 1) {
        image.strokeStyle = colors[group.id]
        image.lineWidth = 3
        image.strokeRect(left, top, tw, th)
      }
      const cx = left + tw / 2
      const cy = top + th / 2
      const tagX = cx < x + w / 2 ? Math.max(65, x - 120) : Math.min(width - 65, x + w + 120)
      const tagY = markerY(used, tagX, cy)
      used.push({x: tagX, y: tagY})
      marker(cx, cy, tagX, tagY, group)
    }
  }
  if (drag) {
    image.lineWidth = 3
    image.strokeStyle = '#fff'
    image.fillStyle = '#6751ec42'
    image.fillRect(drag.x, drag.y, drag.w, drag.h)
    image.strokeRect(drag.x, drag.y, drag.w, drag.h)
  }
}

function line(ctx, x1, y1, x2, y2) {
  ctx.beginPath()
  ctx.moveTo(x1, y1)
  ctx.lineTo(x2, y2)
  ctx.stroke()
}

export function drawWaves(data, groups, band, seconds, offset) {
  const el = chart.canvas
  const w = el.clientWidth
  const h = el.clientHeight
  const ratio = devicePixelRatio
  if (el.width !== Math.round(w * ratio) || el.height !== Math.round(h * ratio)) {
    el.width = Math.round(w * ratio)
    el.height = Math.round(h * ratio)
  }
  chart.setTransform(ratio, 0, 0, ratio, 0, 0)
  chart.clearRect(0, 0, w, h)
  const left = w < 430 ? 57 : 79
  const right = w - 14
  const bottom = h - 23
  const rowHeight = (bottom - 3) / Math.max(1, groups.length)
  chart.lineWidth = 1
  chart.font = '11px Inter, sans-serif'
  chart.textAlign = 'center'
  const ticks = w < 430 ? 4 : 5
  for (let i = 0; i <= ticks * 4; i++) {
    const x = left + (right - left) * i / (ticks * 4)
    chart.strokeStyle = i % 4 === 0 ? '#e3e6ef' : '#f2f3f8'
    line(chart, x, 3, x, bottom)
    if (i % 4 === 0) {
      chart.fillStyle = '#858da1'
      const t = seconds * (i / (ticks * 4) - 1)
      chart.fillText(`${+t.toFixed(2)}s`, x, h - 4)
    }
  }
  if (!groups.length) chart.fillText('在画面中选择监测分区', w / 2, h / 2)
  for (const [i, group] of groups.entries()) {
    const color = colors[group.id]
    const mid = 3 + rowHeight * (i + 0.5)
    chart.lineWidth = 1
    chart.strokeStyle = '#f0f1f6'
    for (const j of [-2, -1, 1, 2]) {
      const y = mid + j * rowHeight / 4
      line(chart, left, y, right, y)
    }
    chart.setLineDash([4, 4])
    chart.strokeStyle = '#d6dae6'
    line(chart, left, mid, right, mid)
    chart.setLineDash([])
    chart.fillStyle = color
    chart.font = '650 12px Inter, sans-serif'
    chart.fillText(`CH-${group.id + 1}`, (left - 12) / 2, mid - 4)
    chart.font = '11px Inter, sans-serif'
    chart.fillStyle = '#798197'
    chart.fillText(group.short, (left - 12) / 2, mid + 14)
    const wave = data?.channels[i]?.[band] ?? []
    if (!wave.length) {
      const warming = band !== 'pulse' && data?.seconds < 20
      chart.fillText(warming ? `预热 ${Math.floor(data.seconds)} / 20 秒` : '等待有效信号', (left + right) / 2, mid - 7)
      continue
    }
    const n = seconds * 30
    const start = Math.max(0, wave.length - n - Math.ceil(offset) - 1)
    const end = wave.length - Math.floor(offset)
    let peak = 0.05
    for (let j = start; j < end; j++) peak = Math.max(peak, Math.abs(wave[j]))
    chart.save()
    chart.beginPath()
    chart.rect(left, mid - rowHeight / 2, right - left, rowHeight)
    chart.clip()
    chart.strokeStyle = color
    chart.lineJoin = 'round'
    chart.lineWidth = 1.9
    chart.beginPath()
    for (let j = start; j < end; j++) {
      const x = right - (wave.length - 1 - j - offset) * (right - left) / n
      chart.lineTo(x, mid - wave[j] / peak * rowHeight * 0.38)
    }
    chart.stroke()
    chart.restore()
  }
}
