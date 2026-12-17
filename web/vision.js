export const width = 960
export const height = 720

export function canvas() {
  const el = document.createElement('canvas')
  el.width = width
  el.height = height
  return el.getContext('2d', { willReadFrequently: true })
}

const crop = canvas()

// Use the same path for the heat map and the alpha mask passed to Rust.
export function pixels(frame, {x, y, w, h, mask}, side) {
  const dest = crop.canvas
  dest.width = Math.ceil(w / side) * side
  dest.height = Math.ceil(h / side) * side
  crop.scale(dest.width / w, dest.height / h)
  crop.translate(-x, -y)
  crop.clip(mask, 'evenodd')
  crop.drawImage(frame, 0, 0)
  return crop.getImageData(0, 0, dest.width, dest.height)
}

export function rectangle(x, y, w, h) {
  const mask = new Path2D()
  mask.rect(x, y, w, h)
  return {x, y, w, h, mask, motion: 0}
}

export function demoFace() {
  const mask = new Path2D()
  mask.moveTo(480, 110)
  mask.bezierCurveTo(350, 110, 304, 221, 314, 330)
  mask.bezierCurveTo(329, 504, 383, 587, 480, 593)
  mask.bezierCurveTo(577, 587, 632, 504, 650, 330)
  mask.bezierCurveTo(660, 221, 610, 110, 480, 110)
  mask.closePath()
  for (const [cx, cy, rx, ry] of [[397, 312, 51, 23], [570, 312, 51, 23],
    [395, 262, 62, 15], [573, 262, 62, 15], [490, 497, 72, 32]]) {
    mask.moveTo(cx + rx, cy)
    mask.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2)
  }
  return { x: 304, y: 106, w: 354, h: 490, mask, motion: 0 }
}

function polygon(path, points) {
  path.moveTo(points[0].x, points[0].y)
  for (const p of points.slice(1)) path.lineTo(p.x, p.y)
  path.closePath()
}

function bounds(points) {
  const xs = points.map(p => p.x)
  const ys = points.map(p => p.y)
  const x = Math.max(0, Math.min(...xs))
  const y = Math.max(0, Math.min(...ys))
  return {x, y, w: Math.min(width, Math.max(...xs)) - x, h: Math.min(height, Math.max(...ys)) - y}
}

// The hand target is the palm, so gaps between fingers never enter the mask.
const palm = [0, 1, 2, 5, 9, 13, 17]
const oval = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
  152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]

export async function createDetector(kind) {
  const { FilesetResolver, FaceLandmarker, HandLandmarker } = await import('./vision.mjs')
  const files = await FilesetResolver.forVisionTasks(new URL('./vision', import.meta.url).href)
  const Detector = kind === 'face' ? FaceLandmarker : HandLandmarker
  const modelAssetPath = new URL(`./vision/${kind}_landmarker.task`, import.meta.url).href
  const model = await Detector.createFromOptions(files, {
    baseOptions: {modelAssetPath},
    runningMode: 'VIDEO',
  })
  const holes = [
    FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
    FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
    FaceLandmarker.FACE_LANDMARKS_LIPS,
  ]
  let previous
  let lastBox
  return {
    close: () => model.close(),
    detect(frame, time) {
      const result = model.detectForVideo(frame, time * 1000)
      const points = (kind === 'face' ? result.faceLandmarks : result.landmarks)[0]
      if (!points) {
        previous = lastBox = null
        return null
      }
      const stable = points.map(({x, y}, i) => {
        x *= width
        y *= height
        if (!previous) return {x, y}
        const p = previous[i]
        const alpha = Math.min(0.85, 0.12 + Math.hypot(p.x - x, p.y - y) * 0.04)
        return { x: p.x + alpha * (x - p.x), y: p.y + alpha * (y - p.y) }
      })
      previous = stable
      const outline = (kind === 'face' ? oval : palm).map(i => stable[i])
      const box = bounds(outline)
      if (box.w < 48 || box.h < 48) return null
      const motion = lastBox ? Math.hypot(
        box.x - lastBox.x, box.y - lastBox.y, box.w - lastBox.w, box.h - lastBox.h
      ) / Math.hypot(box.w, box.h) : 0
      lastBox = box
      const mask = new Path2D()
      polygon(mask, outline.map(p => ({
        x: 0.95 * p.x + 0.05 * (box.x + box.w / 2),
        y: 0.95 * p.y + 0.05 * (box.y + box.h / 2),
      })))
      if (kind === 'face') {
        for (const group of holes) {
          const {x, y, w, h} = bounds(group.map(edge => stable[edge.start]))
          const cx = x + w / 2
          const cy = y + h / 2
          const rx = Math.max(1, w * 0.6)
          mask.moveTo(cx + rx, cy)
          mask.ellipse(cx, cy, rx, Math.max(2, h * 0.68), 0, 0, Math.PI * 2)
          mask.closePath()
        }
      }
      return {...box, mask, motion}
    },
  }
}

export function drawVideo(context, video) {
  const scale = Math.max(width / video.videoWidth, height / video.videoHeight)
  const w = video.videoWidth * scale
  const h = video.videoHeight * scale
  context.save()
  context.translate(width, 0)
  context.scale(-1, 1)
  context.drawImage(video, (width - w) / 2, (height - h) / 2, w, h)
  context.restore()
}
