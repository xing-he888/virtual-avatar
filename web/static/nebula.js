// 记忆海。装饰星尘和数据分开绘制，只有来自快照的节点能被选中。
const $ = (id) => document.getElementById(id)
const sea = $('sea'),
  g = sea.getContext('2d'),
  drawer = document.querySelector('aside')
const kinds = { all: '全部', schema: '图式', concept: '概念', episode: '情景', fact: '事实' }
const colors = { schema: '#ffd08b', concept: '#7ddaff', episode: '#b8b7ff', fact: '#7ce5ca' }
const hues = ['#78dcff', '#f4b585', '#ac9aff', '#7fe2c9', '#ff9eac', '#9dbeff', '#ffda92']
const relations = {
  assoc: '关联',
  diff: '分化',
  about: '主题',
  conflict: '冲突',
  co_occur: '同时出现',
  causal: '归因',
  source: '原话',
  archive: '历史话题',
  topic: '图式',
  support: '支持',
  counter: '反例',
}
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches
let W,
  H,
  S,
  dpr,
  small,
  nodes = [],
  edges = [],
  index = new Map(),
  visible = [],
  layer = 'all'
let previousZoom = 1,
  selected,
  hover,
  zoom = 1,
  angle = 0,
  tilt = 0,
  cx = 0,
  cy = 0,
  tour = false,
  dirty = true
let ax = 0,
  ay = 0,
  az = 1,
  last = 0,
  drag = null,
  travel = 0
function item(tag, text, cls) {
  const el = document.createElement(tag)
  if (cls) el.className = cls
  if (text != null) el.textContent = text
  return el
}
function dot(color) {
  const d = item('i', null, 'dot')
  d.style.setProperty('--color', color)
  return d
}
for (const svg of document.querySelectorAll('button svg,a svg')) svg.setAttribute('viewBox', '0 0 24 24')
if (self !== top) {
  $('back').querySelector('span').textContent = '收起'
  $('back').onclick = (e) => {
    e.preventDefault()
    parent.postMessage('xiaoxing-close-sea', location.origin)
  }
}
$('back').ariaLabel = $('back').textContent.trim()

function random(seed) {
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296
}
function resize() {
  W = innerWidth
  H = innerHeight
  small = W < 700
  S = Math.min(W, H * 1.62)
  dpr = Math.min(2, devicePixelRatio)
  sea.width = W * dpr
  sea.height = H * dpr
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  layout()
}
function layout() {
  // 图式优先，其次按邻居数量安排主要话题。子节点围绕最强来源分布。
  const rnd = random(291)
  const hubs = nodes
    .filter((n) => n.kind === 'schema' || n.kind === 'concept')
    .sort((a, b) => Number(b.kind === 'schema') - Number(a.kind === 'schema') || b.near.size - a.near.size)
  const spots = [
    [-0.205, 0.065],
    [0.19, -0.104],
    [-0.05, -0.144],
    [0.106, 0.126],
    [-0.336, -0.062],
    [0.328, 0.043],
    [-0.139, 0.191],
    [0.302, -0.194],
    [-0.29, 0.205],
  ]
  const placed = []
  function position(n, x, y, space) {
    let i = 0
    while (
      i < 55 &&
      placed.some(
        (p) =>
          Math.abs(x - p.x) < space + p.space &&
          Math.abs(y - p.y) < space + p.space &&
          Math.hypot(x - p.x, y - p.y) < space + p.space,
      )
    ) {
      const a = i * 2.4,
        r = 0.009 * Math.sqrt(++i)
      x = n.x0 + Math.cos(a) * r
      y = n.y0 + Math.sin(a) * r
    }
    n.x = x
    n.y = y
    n.z = (rnd() - 0.5) * 0.08
    n.space = space
    placed.push(n)
  }
  for (const n of nodes) {
    n.star = false
    n.color = colors[n.kind]
    n.x = null
  }
  hubs.forEach((n, i) => {
    n.star = i < spots.length
    const parent = [...n.near.keys()].find((p) => p.kind === 'schema' && p.x != null)
    const a = i * 2.4,
      r = 0.15 + 0.23 * rnd()
    const [x, y] = parent
      ? [parent.x + 0.065, parent.y + 0.044]
      : spots[i] || [r * Math.cos(a), 0.57 * r * Math.sin(a)]
    n.x0 = x
    n.y0 = y
    n.color = n.kind === 'schema' ? colors.schema : hues[i % hues.length]
    n.size = n.star ? [23, 19, 14, 17, 12, 13, 11, 10, 9][i] : 5
    position(n, x, y, n.star ? 0.034 : 0.01)
  })
  for (const n of nodes.filter((n) => n.x == null)) {
    const host = [...n.near.keys()].find((p) => p.x != null)
    const a = rnd() * Math.PI * 2,
      r = host ? 0.041 + rnd() * 0.079 : 0.065 + rnd() * 0.355
    n.x0 = (host?.x || 0) + Math.cos(a) * r
    n.y0 = (host?.y || 0) + Math.sin(a) * r * 0.51 - Math.cos(a) * r * 0.26
    n.size = n.kind === 'fact' ? 5 : 1.7 + rnd() * 2
    if (host && n.kind !== 'fact') n.color = host.color
    position(n, n.x0, n.y0, 0.006)
  }
  dirty = true
}

function project() {
  const cos = Math.cos(angle),
    sin = Math.sin(angle)
  const scale = small ? Math.min(W * 1.06, H * 0.84) : S
  const sy = small ? Math.min(1.96, H / W) : 1
  for (const n of visible) {
    const x = n.x * cos - n.y * 1.55 * sin,
      y = n.x * 0.65 * sin + n.y * cos
    n.px = W * 0.5 + x * scale * az + ax
    n.py = H * 0.5 + (y * Math.cos(tilt) - n.z * Math.sin(tilt)) * scale * sy * az + ay
    n.r = n.size * (small ? 0.72 : 1) * (n.star ? 1.13 : 1) * Math.pow(az, 0.55)
  }
}
const sprites = new Map()
function globe(color, ring) {
  const key = color + ring
  if (sprites.has(key)) return sprites.get(key)
  const sprite = item('canvas')
  sprite.width = sprite.height = 384
  const c = sprite.getContext('2d')
  c.translate(192, 192)
  const halo = c.createRadialGradient(0, 0, 42, 0, 0, 191)
  for (const [s, a] of [
    [0, '91'],
    [0.2, '47'],
    [0.58, '13'],
    [1, '00'],
  ])
    halo.addColorStop(s, color + a)
  c.fillStyle = halo
  c.fillRect(-192, -192, 384, 384)
  function band(a, b) {
    for (let j = 0; j < 14; j++) {
      c.beginPath()
      c.ellipse(0, 0, 76 + j * 2.6, 15 + j * 0.65, -0.4, a, b)
      c.strokeStyle = color + (j === 13 ? 'ac' : j === 11 ? '18' : '62')
      c.lineWidth = j < 10 ? 2.6 : 1
      c.stroke()
    }
  }
  if (ring) band(Math.PI, Math.PI * 2)
  c.save()
  c.beginPath()
  c.arc(0, 0, 54, 0, Math.PI * 2)
  c.clip()
  const grad = c.createRadialGradient(-27, -35, 0, -15, -21, 80)
  for (const [s, v] of [
    [0, '#fffefa'],
    [0.22, color],
    [0.56, color],
    [0.9, '#13213d'],
    [1, '#040c21'],
  ])
    grad.addColorStop(s, v)
  c.fillStyle = grad
  c.fillRect(-55, -55, 110, 110)
  c.rotate(-0.4)
  const rnd = random(43)
  for (let j = 0; j < 110; j++) {
    c.strokeStyle = rnd() > 0.5 ? '#ffffff15' : '#09184218'
    c.lineWidth = rnd() * 4
    c.beginPath()
    c.ellipse(0, rnd() * 130 - 77, 62, 16, 0, 0, Math.PI)
    c.stroke()
  }
  const shade = c.createRadialGradient(30, 33, 8, 17, 20, 68)
  shade.addColorStop(0, '#040920cc')
  shade.addColorStop(0.85, '#0c163500')
  c.fillStyle = shade
  c.fillRect(-80, -80, 160, 160)
  c.restore()
  c.strokeStyle = color
  c.lineWidth = 1.8
  c.beginPath()
  c.arc(0, 0, 54, 0, 7)
  c.stroke()
  if (ring) band(0, Math.PI)
  sprites.set(key, sprite)
  return sprite
}
function circle(x, y, r, color) {
  g.beginPath()
  g.arc(x, y, r, 0, Math.PI * 2)
  g.fillStyle = color
  g.fill()
}
function sparkle(x, y, r, color) {
  g.fillStyle = color
  g.beginPath()
  g.moveTo(x, y - r)
  g.quadraticCurveTo(x, y, x + r * 0.75, y)
  g.quadraticCurveTo(x, y, x, y + r)
  g.quadraticCurveTo(x, y, x - r * 0.75, y)
  g.quadraticCurveTo(x, y, x, y - r)
  g.fill()
}
function draw(time) {
  g.clearRect(0, 0, W, H)
  project()
  const focus = hover || selected
  const rnd = random(85)
  for (let i = 0; i < Math.min(1700, W * 1.12); i++) {
    const x = rnd() * W,
      y = rnd() * H,
      r = rnd()
    g.globalAlpha = (0.18 + 0.54 * r) * (0.78 + 0.22 * Math.sin(i + time * 0.0009))
    circle(x, y, r * 0.88, '#cbe4ff')
    if (r > 0.982) sparkle(x, y, 3 + rnd() * 5, '#dfeeff')
  }
  g.globalAlpha = 1
  for (const n of visible) {
    if (!n.star) continue
    g.beginPath()
    g.ellipse(n.px, n.py, n.r * 5.1, n.r * 2.17, -0.39, 0, Math.PI * 2)
    g.strokeStyle = n.color + (n === focus ? '88' : '32')
    g.lineWidth = 0.75
    g.stroke()
  }
  for (const e of edges) {
    const { a, b } = e
    if (!a.show || !b.show) continue
    const hot = focus === a || focus === b
    if (!hot && (!e.rest || focus)) continue
    const neg = e.polarity < 0
    const x = (a.px + b.px) / 2 + (b.py - a.py) * 0.11,
      y = (a.py + b.py) / 2 - (b.px - a.px) * 0.11
    g.beginPath()
    g.moveTo(a.px, a.py)
    g.quadraticCurveTo(x, y, b.px, b.py)
    g.setLineDash(neg ? [4, 5] : [])
    g.strokeStyle = neg ? (hot ? '#ffa392eb' : '#ff92864d') : hot ? '#95e6ffb5' : '#b6dcff30'
    g.lineWidth = hot ? 1.35 : 0.68
    g.stroke()
    if (hot && !neg) {
      const f = (time * 0.00036 + e.phase) % 1,
        q = 1 - f
      circle(
        a.px * q * q + 2 * x * f * q + b.px * f * f,
        a.py * q * q + 2 * y * f * q + b.py * f * f,
        2,
        '#d8faff',
      )
    }
  }
  g.setLineDash([])
  const labels = []
  for (const n of visible) {
    const { px: x, py: y, r, color } = n
    if (x < -100 || x > W + 100 || y < -100 || y > H + 100) continue
    const active = focus === n,
      lit = active || focus?.near.has(n)
    g.globalAlpha = focus && !lit ? 0.24 : 1
    if (n.star) {
      const d = r * 3.55
      g.drawImage(globe(color, n.size === 23 || n.size === 17 || n.size === 12), x - d, y - d, d * 2, d * 2)
      if (n.kind === 'schema') sparkle(x, y, 2 * r, '#fff8df')
    } else {
      g.shadowColor = color
      g.shadowBlur = lit ? 18 : 9
      if (n.kind === 'fact') sparkle(x, y, r * 2.2, color)
      else circle(x, y, r, color)
      g.shadowBlur = 0
      circle(x, y, r * 0.49, '#fff')
    }
    if (active) {
      g.beginPath()
      g.arc(x, y, r + 8, 0, Math.PI * 2)
      g.strokeStyle = '#fff'
      g.lineWidth = 1
      g.stroke()
    }
    if (n.star || active || (layer === 'fact' && n.kind === 'fact')) labels.push(n)
  }
  g.globalAlpha = 1
  g.textAlign = 'center'
  const boxes = []
  for (const n of labels.sort((a, b) => Number(b === focus) - Number(a === focus))) {
    if (focus && n !== focus && !focus.near.has(n)) continue
    const x = n.px,
      y = n.py + n.r + (small ? 19 : 24)
    const label = n.label.slice(0, 10)
    g.font = (small ? '12px' : '14px') + ' "PingFang SC",sans-serif'
    const w = g.measureText(label).width / 2 + 10
    if (x < w || x > W - w || boxes.some((b) => Math.abs(x - b.x) < w + b.w && Math.abs(y - b.y) < 26))
      continue
    boxes.push({ x, y, w })
    g.shadowColor = '#010714'
    g.shadowBlur = 6
    g.strokeStyle = '#071023b0'
    g.lineWidth = 3
    g.strokeText(label, x, y)
    g.fillStyle = '#f3f8ff'
    g.fillText(label, x, y)
    g.shadowBlur = 0
  }
}
function animate(time) {
  requestAnimationFrame(animate)
  if (time - last < 30 || document.hidden) return
  if (tour) {
    angle += (time - last < 100 ? time - last : 30) * 0.000062
    dirty = true
  }
  last = time
  const decay = reduced ? 1 : 0.21
  if (Math.abs(ax - cx) + Math.abs(ay - cy) + Math.abs(az - zoom) * 100 > 0.05) {
    ax += (cx - ax) * decay
    ay += (cy - ay) * decay
    az += (zoom - az) * decay
    dirty = true
    $('sky').style.transform =
      'translate(' + ax * 0.045 + 'px,' + ay * 0.045 + 'px) scale(' + Math.max(1, 1 + (az - 1) * 0.08) + ')'
  }
  if (dirty || (!reduced && (selected || hover || time % 120 < 35))) draw(reduced ? 0 : time)
  dirty = false
}
function setTour(on) {
  tour = on
  $('tour').setAttribute('aria-pressed', String(on))
  $('tour')
    .querySelector('path')
    .setAttribute('d', on ? 'M8 5v14M16 5v14' : 'M7 4v16l13-8Z')
}
function clearHover() {
  hover = null
  $('tip').hidden = true
  dirty = true
}
function close() {
  if (selected) zoom = previousZoom
  drawer.hidden = true
  $('find').hidden = true
  selected = null
  clearHover()
  cx = cy = 0
}
function reset() {
  close()
  setTour(false)
  zoom = 1
  angle = tilt = 0
}
function filter(k) {
  reset()
  layer = k
  for (const b of $('layers').children) b.setAttribute('aria-pressed', String(b.dataset.kind === k))
  visible = nodes.filter((n) => (n.show = k === 'all' || k === n.kind))
  $('stats').replaceChildren(
    item('b', visible.length),
    ' 颗记忆星　',
    item('b', edges.filter((e) => e.a.show && e.b.show).length),
    ' 条关联',
  )
}
function row(n, meta) {
  const b = item('button', null, 'row')
  b.append(dot(n.color), item('span', n.kind === 'fact' ? n.text : n.label), item('small', meta))
  b.onclick = () => select(n)
  return b
}
function select(n) {
  if (!n.show) filter('all')
  if (!selected) previousZoom = zoom
  clearHover()
  setTour(false)
  selected = n
  $('find').hidden = true
  drawer.hidden = false
  project()
  zoom = Math.max(1.35, zoom)
  cx = (small ? 0 : -Math.min(190, W * 0.2)) - ((n.px - W / 2 - ax) * zoom) / az
  cy = (small ? -H * 0.19 : 0) - ((n.py - H / 2 - ay) * zoom) / az
  const d = $('detail')
  d.replaceChildren()
  const tag = item('span', (n.legacy ? '历史对话 · ' : '') + kinds[n.kind])
  tag.style.color = n.color
  d.append(tag)
  d.append(item('h2', n.kind === 'episode' ? '那时你说' : n.label))
  if (n.t) d.append(item('time', new Date(n.t * 1000).toLocaleString('zh-CN')))
  for (const text of n.quotes?.length ? n.quotes : [n.text]) if (text) d.append(item('p', text))
  if (n.context) d.append(item('p', '情境 · ' + n.context))
  if (n.legacy && n.kind === 'concept') d.append(item('p', '按原话中的关键词归集，仅用于浏览历史对话。'))
  if (n.valence != null)
    d.append(item('p', '情绪底色 · ' + (n.valence > 0.1 ? '愉悦' : n.valence < -0.1 ? '低落' : '平静')))
  for (const [key, name] of Object.entries({ truth: '置信度', recall: '可提取性', stability: '稳定度' })) {
    if (n[key] == null) continue
    const line = item('div', null, 'meter'),
      pct = Math.round(n[key] * 100) + '%'
    line.style.setProperty('--pct', pct)
    line.append(name, item('i'), pct)
    d.append(line)
  }
  d.append(item('h3', '关联记忆  ·  ' + n.near.size))
  for (const [other, e] of n.near) {
    const date = other.t
      ? new Date(other.t * 1000).toLocaleString('zh-CN', {
          month: 'numeric',
          day: 'numeric',
          hour: '2-digit',
          minute: '2-digit',
        })
      : ''
    const meta =
      e.rel === 'archive'
        ? date || '历史话题'
        : (e.polarity < 0 ? '− ' : '+ ') +
          (relations[e.rel] || e.rel) +
          (e.weight != null ? ' ' + e.weight.toFixed(2) : '')
    const b = row(other, meta)
    b.lastChild.style.color = e.polarity < 0 ? '#ffa397' : '#9bdefc'
    if (e.context) b.title = e.context
    d.append(b)
  }
  drawer.scrollTop = 0
}
function find() {
  const q = $('query').value.trim().toLowerCase()
  const matches = nodes.filter((n) =>
    [n.label, n.text, n.context, ...(n.quotes || [])].join(' ').toLowerCase().includes(q),
  )
  const list = $('results')
  list.replaceChildren()
  function more(start) {
    list.append(...matches.slice(start, start + 80).map((n) => row(n, kinds[n.kind])))
    if (matches.length > start + 80) {
      const next = item('button', '显示更多', 'row')
      next.onclick = () => {
        next.remove()
        more(start + 80)
      }
      list.append(next)
    }
  }
  more(0)
  list.scrollTop = 0
  if (!matches.length) $('results').append(item('p', '没有找到相关记忆'))
}
$('search').onclick = () => {
  if (!$('find').hidden) {
    close()
    return
  }
  close()
  $('find').hidden = false
  $('query').value = ''
  find()
  $('query').focus()
}
$('query').oninput = find
$('query').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.isComposing) $('results').firstElementChild?.click()
}
$('clear').onclick = $('close').onclick = close
$('tour').onclick = () => {
  close()
  setTour(!tour)
}
$('home').onclick = reset
function scale(f, x = W / 2, y = H / 2) {
  const next = Math.min(5, Math.max(0.55, zoom * f))
  cx = ((cx + W / 2 - x) * next) / zoom + x - W / 2
  cy = ((cy + H / 2 - y) * next) / zoom + y - H / 2
  zoom = next
  clearHover()
}
$('plus').onclick = () => scale(1.25)
$('minus').onclick = () => scale(0.8)
sea.onwheel = (e) => {
  e.preventDefault()
  scale(Math.exp(-e.deltaY * 0.0013), e.clientX, e.clientY)
}
function hit(x, y) {
  let best = Infinity,
    found = null
  for (const n of visible) {
    const dist = Math.hypot(x - n.px, y - n.py)
    if (
      n.star &&
      Math.abs(x - n.px) < n.label.length * 7 &&
      Math.abs(y - n.py - n.r - (small ? 15 : 19)) < 10
    )
      return n
    if (dist < Math.max(small ? 13 : 9, n.r + 4) && dist < best) {
      found = n
      best = dist
    }
  }
  return found
}
const touch = new Map()
sea.onpointerdown = (e) => {
  sea.setPointerCapture(e.pointerId)
  touch.set(e.pointerId, e)
  setTour(false)
  clearHover()
  travel = 0
  drag = e
  sea.style.cursor = 'grabbing'
}
sea.onpointermove = (e) => {
  const x = e.clientX,
    y = e.clientY
  if (drag) {
    if (touch.size === 2) {
      const [a, b] = [...touch.values()],
        before = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)
      touch.set(e.pointerId, e)
      const [u, v] = [...touch.values()]
      if (before) scale(Math.hypot(u.clientX - v.clientX, u.clientY - v.clientY) / before)
      travel = 20
      return
    }
    const dx = x - drag.clientX,
      dy = y - drag.clientY
    travel += Math.hypot(dx, dy)
    if (zoom > 1.05 || e.shiftKey) {
      cx += dx
      cy += dy
    } else {
      angle += dx * 0.004
      tilt = Math.max(-1.2, Math.min(1.2, tilt + dy * 0.005))
    }
    touch.set(e.pointerId, e)
    drag = e
    dirty = true
    return
  }
  if (e.pointerType === 'touch') return
  hover = hit(x, y)
  dirty = true
  sea.style.cursor = hover ? 'pointer' : 'grab'
  const tip = $('tip')
  tip.hidden = !hover
  if (hover) {
    tip.textContent = (hover.text || hover.label).slice(0, 85) + ' · ' + hover.near.size + ' 个关联'
    tip.style.left = Math.min(x + 16, W - tip.offsetWidth - 12) + 'px'
    tip.style.top = Math.max(12, y - tip.offsetHeight - 16) + 'px'
  }
}
sea.onpointerup = (e) => {
  touch.delete(e.pointerId)
  drag = touch.values().next().value
  sea.style.cursor = 'grab'
  if (travel < 5 && !drag) {
    const n = hit(e.clientX, e.clientY)
    if (n) select(n)
    else close()
  }
}
sea.onpointercancel = () => {
  touch.clear()
  drag = null
  clearHover()
}
sea.onpointerleave = clearHover
window.onkeydown = (e) => {
  if (e.key === 'Escape') close()
  if (e.target.tagName === 'INPUT') return
  if (e.key === '/') {
    e.preventDefault()
    $('search').click()
  }
  if (e.key === '+' || e.key === '=') scale(1.25)
  if (e.key === '-') scale(0.8)
  if (e.key === '0') reset()
}
window.onresize = () => {
  resize()
  if (selected) select(selected)
}
async function load() {
  $('reload').disabled = true
  reset()
  try {
    const res = await fetch('/api/nebula', { cache: 'no-store' })
    if (!res.ok) throw Error(res.status)
    const data = await res.json()
    if (data.meta.version !== 2) throw Error('version')
    nodes = data.nodes
    index = new Map(nodes.map((n) => [n.id, n]))
    for (const n of nodes) n.near = new Map()
    edges = []
    for (const e of data.edges) {
      const a = index.get(e.source),
        b = index.get(e.target)
      if (!a || !b) continue
      const prior = a.near.get(b)
      if (prior && prior.polarity === e.polarity) continue
      e.a = a
      e.b = b
      e.phase = (edges.length * 0.618) % 1
      e.rest = a.near.size < 5 && b.near.size < 5
      if (!prior || e.polarity < 0) {
        a.near.set(b, e)
        b.near.set(a, e)
      }
      edges.push(e)
    }
    $('layers').replaceChildren()
    for (const [k, name] of Object.entries(kinds)) {
      const b = item('button', name)
      b.dataset.kind = k
      if (colors[k]) b.prepend(dot(colors[k]))
      b.disabled = k !== 'all' && !nodes.some((n) => n.kind === k)
      if (b.disabled) b.title = '还没有' + name + '记忆'
      b.onclick = () => filter(k)
      $('layers').append(b)
    }
    layout()
    filter('all')
    $('notice').hidden = !!nodes.length
    $('notice').textContent = '和小星聊聊天，点亮第一颗记忆星。'
  } catch (err) {
    $('notice').hidden = false
    $('notice').textContent = '暂时无法读取记忆，请点击右上角刷新。'
    console.error(err)
  } finally {
    $('reload').disabled = false
  }
}
$('reload').onclick = load
resize()
load()
requestAnimationFrame(animate)
