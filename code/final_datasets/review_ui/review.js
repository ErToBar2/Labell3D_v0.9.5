/* Crop review UI; edit transactions, hit tests and shortcuts come from Labell3d. */
(() => {
'use strict';
const $ = id => document.getElementById(id);
const canvas = $('canvas'), originalCanvas = $('original-canvas');
const copy = value => JSON.parse(JSON.stringify(value));
const colors = {0: '#39e091', 255: '#ffac43'};
const names = {pending: 'Unreviewed', reviewed: 'Approved', rejected: 'Excluded'};
let info, tile = null, rows = [], selected = null, activeClass = 0, tool = 'select';
let rgb = null, overlay = null, originalOverlay = null;
let view = {zoom: 1, cx: 0, cy: 0}, draft = null, edit = null, stroke = null, drag = null;
let busy = false, loading = false, hiddenLabels = false, suppressContext = false, cursor = null;
let noteDirty = false, noteTimer, searchTimer, exportTimer, drawFrame;

function error(value) {
  const message = value instanceof Error ? value.message : String(value);
  $('error').querySelector('span').textContent = message;
  $('error').hidden = false;
  $('save-state').textContent = 'Action not saved · ' + message;
  $('save-state').style.color = '#ff9297';
}
function status(message) {
  $('save-state').textContent = message;
  $('save-state').style.color = '';
}
const guard = fn => (...args) => Promise.resolve().then(() => fn(...args)).catch(error);
async function request(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Review-Token': info.token},
    body: JSON.stringify(data)
  });
  const value = await response.json();
  if (!response.ok) throw Error(value.error || 'Local reviewer request failed.');
  return value;
}
function image(url) {
  return new Promise((resolve, reject) => {
    const result = new Image();
    result.onload = () => resolve(result);
    result.onerror = () => reject(Error('Cannot load ' + url));
    result.src = url;
  });
}
function transactionOpen() { return !!(draft || edit || stroke); }
function ensureIdle() {
  if (busy || loading) return false;
  if (transactionOpen()) {
    status('Apply with Enter or cancel with Esc before continuing.');
    return false;
  }
  return true;
}
function matches(row) {
  if ($('bridge').value && row.bridge !== $('bridge').value) return false;
  const filter = $('filter').value;
  if (filter === 'changed' && !row.changed) return false;
  if (filter === 'noted' && !row.note) return false;
  if (['pending', 'reviewed', 'rejected'].includes(filter) && row.status !== filter) return false;
  const search = $('search').value.trim().toLowerCase();
  return !search || [row.id, row.bridge, row.camera, ...row.groups].join(' ').toLowerCase().includes(search);
}
function filterRows() {
  rows = info.rows.filter(matches);
  $('queue-count').textContent = rows.length.toLocaleString();
  const index = rows.findIndex(row => row.id === tile?.id);
  $('position').textContent = index >= 0 ? `${index + 1} / ${rows.length}` : `— / ${rows.length}`;
  renderQueue();
}
function updateProgress() {
  const count = {pending: 0, reviewed: 0, rejected: 0};
  for (const row of info.rows) count[row.status]++;
  const done = count.reviewed + count.rejected;
  $('progress-label').textContent = `${done.toLocaleString()} / ${info.rows.length.toLocaleString()} reviewed`;
  $('edited-count').textContent = info.rows.filter(row => row.changed).length.toLocaleString() + ' edited';
  $('progress').max = info.rows.length;
  $('progress').value = done;
  info.counts = count;
}
function renderQueue() {
  if (!info) return;
  // Only render the visible portion, including some overscan for smooth scrolling.
  const list = $('queue-list'), height = 55;
  const start = Math.max(0, Math.floor(list.scrollTop / height) - 5);
  const stop = Math.min(rows.length, start + Math.ceil((list.clientHeight || 600) / height) + 12);
  const fragment = document.createDocumentFragment();
  const top = document.createElement('div'); top.style.height = start * height + 'px'; fragment.append(top);
  for (const row of rows.slice(start, stop)) {
    const button = document.createElement('button');
    button.className = 'queue-row' + (row.id === tile?.id ? ' active' : '');
    button.dataset.id = row.id;
    button.setAttribute('role', 'listitem');
    if (row.id === tile?.id) button.setAttribute('aria-current', 'true');
    button.title = `${row.camera} · crop (${row.x}, ${row.y}) · ${names[row.status]}`;
    const title = document.createElement('span'); title.className = 'row-title';
    const strong = document.createElement('strong'); strong.textContent = row.id; title.append(strong);
    if (row.changed) { const mark = document.createElement('span'); mark.className = 'changed-mark'; mark.textContent = 'EDITED'; title.append(mark); }
    const dot = document.createElement('i'); dot.className = 'review-dot ' + row.status; title.append(dot);
    const small = document.createElement('small'); small.textContent = row.bridge + ' · ' + row.camera;
    button.append(title, small); fragment.append(button);
  }
  const bottom = document.createElement('div'); bottom.style.height = Math.max(0, rows.length - stop) * height + 'px'; fragment.append(bottom);
  list.replaceChildren(fragment);
}
function revealQueue() {
  const index = rows.findIndex(row => row.id === tile?.id);
  if (index < 0) return;
  const list = $('queue-list'), y = index * 55;
  if (y < list.scrollTop || y + 55 > list.scrollTop + list.clientHeight) {
    list.scrollTop = Math.max(0, y - list.clientHeight / 2);
  }
  renderQueue();
}
function saveSession() {
  return request('/api/session', {active: tile?.id, bridge: $('bridge').value,
    filter: $('filter').value, search: $('search').value});
}
async function show(identity) {
  if (!ensureIdle()) return;
  await flushNote();
  loading = true; controls(); status('Opening crop…');
  try {
    const next = await request('/api/tile/' + encodeURIComponent(identity));
    const images = await Promise.all([
      image('/asset/image/' + identity),
      image('/asset/overlay/' + identity + '?v=' + next.version),
      image('/asset/original-overlay/' + identity)
    ]);
    tile = next; [rgb, overlay, originalOverlay] = images;
    $('empty').hidden = true;
    selected = null; tool = 'select'; noteDirty = false;
    view = {zoom: 1, cx: tile.width / 2, cy: tile.height / 2};
    $('note').value = tile.note;
    $('error').hidden = true;
    updateTile(); filterRows(); revealQueue();
    status(tile.changed ? 'Edits saved locally' : 'Original C · ready to review');
    await saveSession();
    // Keep the next RGB in browser cache without changing review state.
    const nextRow = rows[rows.findIndex(row => row.id === identity) + 1];
    if (nextRow) { const preload = new Image(); preload.src = '/asset/image/' + nextRow.id; }
  } finally { loading = false; controls(); render(); }
}
async function mutate(operation, selectLast = false) {
  if (!tile || busy || loading) return false;
  busy = true; controls(); status('Saving…');
  const identity = tile.id;
  try {
    const next = await request('/api/tile/' + identity, {...operation, version: tile.version});
    const nextOverlay = await image('/asset/overlay/' + identity + '?v=' + next.version);
    if (next.version !== tile.version) info.revision++;
    tile = next; overlay = nextOverlay;
    if (selectLast) selected = tile.annotations.at(-1)?.id || null;
    else if (!tile.annotations.some(item => item.id === selected)) selected = null;
    const row = info.rows.find(row => row.id === identity);
    Object.assign(row, {status: tile.status, changed: tile.changed, note: tile.note, version: tile.version});
    updateTile(); updateProgress(); filterRows();
    status('Saved locally · ' + new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', second: '2-digit'}));
    return true;
  } finally { busy = false; controls(); render(); }
}
async function flushNote() {
  clearTimeout(noteTimer);
  if (!noteDirty || !tile) return;
  if (busy || loading) { noteTimer = setTimeout(guard(flushNote), 350); return; }
  const note = $('note').value;
  noteDirty = false;
  try { await mutate({kind: 'note', note}); }
  catch (e) { noteDirty = true; throw e; }
}
async function navigate(direction = 1, pendingOnly = false, after = null) {
  if (!ensureIdle()) return;
  await flushNote();
  const candidates = (pendingOnly ? rows.filter(row => row.status === 'pending') : rows);
  if (!candidates.length) { status('No crops left in this queue.'); return; }
  const identity = after || tile?.id || '';
  const index = candidates.findIndex(row => row.id === identity);
  let target;
  if (index >= 0) target = candidates[(index + direction + candidates.length) % candidates.length];
  else if (direction > 0) target = candidates.find(row => row.id > identity) || candidates[0];
  else target = [...candidates].reverse().find(row => row.id < identity) || candidates.at(-1);
  await show(target.id);
}
async function decide(value, advance = true) {
  if (!ensureIdle()) return;
  await flushNote();
  const identity = tile?.id;
  if (await mutate({kind: 'decision', status: value})) {
    if (advance) await navigate(1, false, identity);
    else await saveSession();
  }
}
function updateTile() {
  if (!tile) return;
  const row = info.rows.find(row => row.id === tile.id);
  $('tile-title').textContent = tile.id + ' · ' + row.bridge;
  $('tile-context').textContent = `${row.camera} · crop (${row.x}, ${row.y}) · ${tile.width} × ${tile.height}`;
  $('decision-badge').textContent = names[tile.status];
  $('decision-badge').className = 'badge ' + tile.status;
  $('mask-counts').textContent = `${tile.foreground.toLocaleString()} damage / ${tile.ignored.toLocaleString()} ignore px`;
  $('draft-badge').textContent = tile.changed ? 'CURRENT · YOUR SAVED EDITS' : 'CURRENT · ORIGINAL C';
  $('label-count').textContent = tile.annotations.length;
  $('blackout-note').hidden = !tile.protected;
  if (!noteDirty && document.activeElement !== $('note')) $('note').value = tile.note;
  const metadata = $('metadata'); metadata.replaceChildren();
  for (const [key, value] of [['Bridge', row.bridge], ['Camera', row.camera], ['Crop', `(${row.x}, ${row.y}) · ${tile.width} × ${tile.height}`],
    ['Source groups', row.groups.join(', ') || 'None'], ['Source photo', tile.metadata.source_image]]) {
    const line = document.createElement('div'), label = document.createElement('strong');
    label.textContent = key + ': '; line.append(label, String(value)); metadata.append(line);
  }
  renderAnnotations(); controls(); render();
}
function renderAnnotations() {
  const list = $('annotation-list'); list.replaceChildren();
  for (const [index, item] of (tile?.annotations || []).entries()) {
    const button = document.createElement('button'); button.className = 'annotation' + (item.id === selected ? ' selected' : '');
    button.dataset.id = item.id; button.setAttribute('role', 'listitem');
    const dot = document.createElement('i'); dot.className = 'dot ' + (item.classId === 0 ? 'damage' : 'ignore');
    const label = document.createElement('span'); label.textContent = `${index + 1} · ${item.classId === 0 ? 'Delamination' : 'Ignore'}`;
    const small = document.createElement('small'); small.textContent = `${item.points.length} vertices · ${item.id.startsWith('c:') ? 'C annotation' : 'Manual / revised'}`;
    button.append(dot, label, small); list.append(button);
  }
  if (tile && !tile.annotations.length) list.textContent = 'Background-only crop. Draw or paint missing damage, or approve as background.';
  const item = tile?.annotations.find(item => item.id === selected);
  if (item) $('selected-class').value = item.classId;
}
function controls() {
  const blocked = busy || loading || !tile;
  const transaction = !!(draft || edit);
  for (const id of ['bridge', 'filter', 'search']) $(id).disabled = busy || loading || transaction || !!stroke;
  for (const id of ['previous', 'next', 'next-pending', 'approve', 'exclude', 'pending', 'restore', 'change-class']) {
    $(id).disabled = blocked || transaction || !!stroke;
  }
  $('delete').disabled = blocked || transaction || !selected;
  $('edit-tool').disabled = blocked || !!draft || !!stroke || (!selected && !edit);
  $('apply').disabled = blocked;
  $('undo').disabled = blocked || !(draft?.points.length || edit?.past.length || (!transaction && tile?.undo));
  $('redo').disabled = blocked || !(draft?.redoPoints?.length || edit?.future.length || (!transaction && tile?.redo));
  $('export').disabled = blocked || transaction || !!stroke || info?.export?.status === 'running';
  for (const [id, value] of [['select-tool', 'select'], ['draw-tool', 'draw'], ['edit-tool', 'edit'], ['brush-tool', 'brush'], ['erase-tool', 'erase']]) {
    $(id).classList.toggle('selected', tool === value);
  }
  $('damage-class').classList.toggle('selected', (edit?.work.classId ?? activeClass) === 0);
  $('ignore-class').classList.toggle('selected', (edit?.work.classId ?? activeClass) === 255);
  $('transaction').hidden = !transaction;
  $('transaction-label').textContent = edit ? 'Editing polygon · unsaved' : `Drawing · ${draft?.points.length || 0} vertices`;
  $('transaction').querySelector('span').textContent = edit ? 'Drag vertices · Shift-click edge adds · Right-click vertex removes' : 'Click vertices · Right-click undo · Double-click finish';
  $('hint').textContent = edit ? 'Drag a handle · Shift-click an edge to add · Right-click a handle to remove' :
    draft ? 'Click to place vertices · Double-click or Enter finishes · Esc cancels' :
    tool === 'brush' || tool === 'erase' ? 'Drag to ' + (tool === 'erase' ? 'erase to background' : 'paint ' + (activeClass === 0 ? 'damage' : 'ignore')) + ' · [ / ] changes size · Right-drag pans' :
    'Click to select · Scroll to zoom · Right-drag to pan';
  canvas.style.cursor = ['draw', 'brush', 'erase'].includes(tool) ? 'crosshair' : 'default';
}
function transform(surface = canvas) {
  const w = surface.clientWidth, h = surface.clientHeight;
  const scale = tile ? Math.min(w / tile.width, h / tile.height) * view.zoom : 1;
  return {w, h, scale, x: w / 2 - view.cx * scale, y: h / 2 - view.cy * scale};
}
function localPoint(event) {
  const rect = canvas.getBoundingClientRect(); return [event.clientX - rect.left, event.clientY - rect.top];
}
function imagePoint(event, clamp = false) {
  const p = localPoint(event), t = transform();
  const q = [(p[0] - t.x) / t.scale, (p[1] - t.y) / t.scale];
  return clamp ? [Math.max(0, Math.min(tile.width, q[0])), Math.max(0, Math.min(tile.height, q[1]))] : q;
}
function inImage(p) { return p[0] >= 0 && p[1] >= 0 && p[0] <= tile.width && p[1] <= tile.height; }
function drawPath(ctx, points, close = true) {
  if (!points.length) return;
  ctx.beginPath(); ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  if (close) ctx.closePath();
}
function paint(surface, reference = false) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2), t = transform(surface);
  if (!t.w || !t.h) return;
  const width = Math.round(t.w * ratio), height = Math.round(t.h * ratio);
  if (surface.width !== width || surface.height !== height) { surface.width = width; surface.height = height; }
  const ctx = surface.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, t.w, t.h);
  if (!tile || !rgb) return;
  ctx.save(); ctx.translate(t.x, t.y); ctx.scale(t.scale, t.scale);
  ctx.imageSmoothingEnabled = t.scale < 2;
  ctx.drawImage(rgb, 0, 0);
  const mode = $('display').value;
  if (reference) {
    ctx.globalAlpha = Number($('opacity').value); ctx.drawImage(originalOverlay, 0, 0); ctx.globalAlpha = 1;
  } else {
    if (!hiddenLabels && ['both', 'mask'].includes(mode)) {
      ctx.globalAlpha = Number($('opacity').value); ctx.drawImage(overlay, 0, 0); ctx.globalAlpha = 1;
    }
    if (!hiddenLabels && ['both', 'outlines'].includes(mode)) {
      for (const item of tile.annotations) {
        if (edit?.labelId === item.id) continue;
        ctx.strokeStyle = item.id === selected ? '#f0ffab' : colors[item.classId];
        ctx.lineWidth = (item.id === selected ? 2.5 : 1.2) / t.scale;
        drawPath(ctx, item.points); ctx.stroke();
      }
    }
    const transaction = edit ? edit.work : draft;
    if (transaction) {
      ctx.strokeStyle = '#f2ffb2'; ctx.fillStyle = '#edff8f22'; ctx.lineWidth = 2 / t.scale;
      const points = transaction.points;
      drawPath(ctx, points, !!edit); if (edit) ctx.fill(); ctx.stroke();
      if (draft && points.length && cursor) { ctx.setLineDash([5 / t.scale, 4 / t.scale]); ctx.beginPath(); ctx.moveTo(...points.at(-1)); ctx.lineTo(...cursor); ctx.stroke(); ctx.setLineDash([]); }
      for (const p of points) { ctx.fillStyle = '#13221b'; ctx.strokeStyle = '#eaffaa'; ctx.beginPath(); ctx.arc(...p, 4.5 / t.scale, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); }
    }
    if (stroke) {
      ctx.strokeStyle = stroke.classId === -1 ? '#10151ccc' : colors[stroke.classId] + 'aa';
      ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = stroke.radius * 2; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      drawPath(ctx, stroke.points, false); ctx.stroke();
      for (const p of [stroke.points[0], stroke.points.at(-1)]) { ctx.beginPath(); ctx.arc(...p, stroke.radius, 0, Math.PI * 2); ctx.fill(); }
    }
    if (cursor && ['brush', 'erase'].includes(tool)) {
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1 / t.scale; ctx.beginPath(); ctx.arc(...cursor, Number($('brush-size').value), 0, Math.PI * 2); ctx.stroke();
    }
  }
  ctx.restore();
  if (!reference) $('zoom-label').textContent = Math.round(t.scale * 100) + '%';
}
function render() {
  if (drawFrame) return;
  drawFrame = requestAnimationFrame(() => { drawFrame = null; paint(canvas); if ($('compare').checked) paint(originalCanvas, true); });
}
function fit(selectedOnly = false) {
  if (!tile) return;
  const item = tile.annotations.find(item => item.id === selected);
  if (!selectedOnly || !item) view = {zoom: 1, cx: tile.width / 2, cy: tile.height / 2};
  else {
    const xs = item.points.map(p => p[0]), ys = item.points.map(p => p[1]);
    const width = Math.max(40, Math.max(...xs) - Math.min(...xs)) * 1.5;
    const height = Math.max(40, Math.max(...ys) - Math.min(...ys)) * 1.5;
    view = {cx: (Math.max(...xs) + Math.min(...xs)) / 2, cy: (Math.max(...ys) + Math.min(...ys)) / 2,
      zoom: Math.min(canvas.clientWidth / width, canvas.clientHeight / height) / Math.min(canvas.clientWidth / tile.width, canvas.clientHeight / tile.height)};
  }
  render();
}
function choose(identity) {
  if (transactionOpen() || busy || loading) return;
  selected = identity;
  const item = tile.annotations.find(item => item.id === identity);
  if (item) activeClass = item.classId;
  renderAnnotations(); controls(); render();
}
function chooseAt(p) {
  const hits = tile.annotations.filter(item => L3Edit.hitPolygon(item.points, p, 4 / transform().scale));
  hits.sort((a, b) => L3.area(a.points) - L3.area(b.points));
  const previous = hits.findIndex(item => item.id === selected);
  choose(hits.length ? hits[(previous + 1) % hits.length].id : null);
}
function setClass(value) {
  activeClass = value;
  if (edit) edit.change(work => { work.classId = value; });
  controls(); render();
}
function setTool(value) {
  if (!tile || busy || loading) return;
  if (draft || edit) { status('Apply with Enter or cancel with Esc first.'); return; }
  tool = value;
  if (value === 'draw') {
    draft = {points: [], world: [], classId: activeClass, redoPoints: []};
    status('Draft polygon · Enter applies; Esc cancels');
  }
  canvas.focus(); controls(); render();
}
function startEdit() {
  if (edit) return applyTransaction();
  if (!ensureIdle()) return;
  const item = tile?.annotations.find(item => item.id === selected);
  if (!item) { status('Select an annotation on the image or in the list first.'); return; }
  edit = new L3Edit.Session({id: item.id, classId: item.classId}, {kind: '2d', points: item.points});
  tool = 'edit'; canvas.focus(); status('Editing polygon · Enter applies; Esc cancels'); controls(); render();
}
function cancelTransaction() {
  draft = null; edit = null; stroke = null; drag = null; tool = 'select';
  controls(); render(); status('Ready · committed edits are saved');
}
async function applyTransaction() {
  if (!tile || busy || loading) return;
  const current = edit?.work || draft;
  if (!current) return;
  const points = copy(current.points);
  if (points.length > 2 && Math.hypot(points[0][0] - points.at(-1)[0], points[0][1] - points.at(-1)[1]) < .01) points.pop();
  if (points.length < 3 || (points.length <= 2000 && !L3.validPolygon(points, .00001))) {
    throw Error('Use at least three non-crossing vertices.');
  }
  const operation = {kind: edit ? 'replace' : 'add', id: edit?.labelId, classId: edit?.work.classId ?? activeClass,
    points: points.map(p => [p[0] / tile.width, p[1] / tile.height])};
  const previousDraft = draft, previousEdit = edit;
  draft = null; edit = null;
  try {
    if (await mutate(operation, !previousEdit)) { tool = 'select'; controls(); render(); }
  } catch (e) { draft = previousDraft; edit = previousEdit; controls(); render(); throw e; }
}
async function history(direction) {
  if (!tile || busy || loading || stroke) return;
  if (draft) {
    (direction === 'undo' ? L3History.undoVertex : L3History.redoVertex)(draft);
    controls(); render(); return;
  }
  if (edit) { edit.travel(direction); controls(); render(); return; }
  await flushNote(); await mutate({kind: direction});
}
async function removeSelected() {
  if (ensureIdle() && selected) await mutate({kind: 'delete', id: selected});
}
function resizeBrush(delta) {
  $('brush-size').value = Math.max(1, Math.min(100, Number($('brush-size').value) + delta));
  $('brush-size-label').textContent = $('brush-size').value + ' px'; render();
}

canvas.addEventListener('pointerdown', guard(event => {
  if (!tile || busy || loading) return;
  canvas.focus();
  const p = imagePoint(event), t = transform();
  if (event.button === 1 || event.button === 2) {
    if (draft || (edit && L3Edit.nearestVertex(edit.work.points, p, 12 / t.scale) >= 0)) return;
    drag = {kind: 'pan', start: localPoint(event), cx: view.cx, cy: view.cy, moved: false};
    suppressContext = false; canvas.setPointerCapture(event.pointerId); event.preventDefault(); return;
  }
  if (event.button !== 0 || !inImage(p)) return;
  if (edit) {
    if (event.shiftKey) {
      const edge = L3Edit.nearestEdge(edit.work.points, p, 12 / t.scale);
      if (edge) edit.change(work => work.points.splice(edge.index + 1, 0, edge.point));
    } else {
      const vertex = L3Edit.nearestVertex(edit.work.points, p, 12 / t.scale);
      if (vertex >= 0) { drag = {kind: 'vertex', index: vertex, before: edit.snapshot()}; canvas.setPointerCapture(event.pointerId); }
    }
    controls(); render(); return;
  }
  if (draft) {
    if (!draft.points.length || Math.hypot(...p.map((v, i) => v - draft.points.at(-1)[i])) * t.scale > 2) {
      L3History.appendVertex(draft, p);
    }
    controls(); render(); return;
  }
  if (tool === 'brush' || tool === 'erase') {
    stroke = {kind: 'brush', classId: tool === 'erase' ? -1 : activeClass, id: selected,
      radius: Number($('brush-size').value), points: [p]};
    canvas.setPointerCapture(event.pointerId); controls(); render(); return;
  }
  chooseAt(p);
}));
canvas.addEventListener('pointermove', event => {
  if (!tile) return;
  cursor = imagePoint(event, true);
  $('pixel-info').textContent = `${Math.round(cursor[0])}, ${Math.round(cursor[1])} px`;
  if (drag?.kind === 'pan') {
    const p = localPoint(event), scale = transform().scale;
    view.cx = drag.cx - (p[0] - drag.start[0]) / scale;
    view.cy = drag.cy - (p[1] - drag.start[1]) / scale;
    if (Math.hypot(...p.map((v, i) => v - drag.start[i])) > 3) { drag.moved = true; suppressContext = true; }
  } else if (drag?.kind === 'vertex' && edit) edit.work.points[drag.index] = cursor;
  else if (stroke) {
    const last = stroke.points.at(-1);
    if (Math.hypot(cursor[0] - last[0], cursor[1] - last[1]) > .5) stroke.points.push(cursor);
  }
  render();
});
canvas.addEventListener('pointerup', guard(async event => {
  if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  if (drag?.kind === 'vertex' && edit) edit.record(drag.before);
  drag = null;
  if (stroke) {
    const operation = stroke; stroke = null;
    await mutate(operation, !selected);
  }
  controls(); render();
}));
canvas.addEventListener('pointercancel', () => {
  if (drag?.kind === 'vertex' && edit) edit.work = drag.before;
  drag = null; stroke = null; controls(); render();
});
canvas.addEventListener('pointerleave', () => { if (!stroke && !drag) cursor = null; render(); });
canvas.addEventListener('contextmenu', event => {
  event.preventDefault();
  if (suppressContext) { suppressContext = false; return; }
  if (draft) L3History.undoVertex(draft);
  else if (edit) {
    const index = L3Edit.nearestVertex(edit.work.points, imagePoint(event), 12 / transform().scale);
    if (index >= 0 && edit.work.points.length > 3) edit.change(work => work.points.splice(index, 1));
  }
  controls(); render();
});
canvas.addEventListener('dblclick', guard(event => { event.preventDefault(); if (draft) return applyTransaction(); }));
canvas.addEventListener('wheel', event => {
  event.preventDefault(); if (!tile || stroke) return;
  const p = imagePoint(event), q = localPoint(event);
  view.zoom = Math.max(.25, Math.min(64, view.zoom * Math.exp(-event.deltaY * .0015)));
  const scale = transform().scale;
  view.cx = p[0] - (q[0] - canvas.clientWidth / 2) / scale;
  view.cy = p[1] - (q[1] - canvas.clientHeight / 2) / scale;
  render();
}, {passive: false});

async function changeFilter() {
  if (!ensureIdle()) return;
  await flushNote();
  $('queue-list').scrollTop = 0; filterRows();
  if (rows.length && !rows.some(row => row.id === tile?.id)) await show(rows[0].id);
  else if (!rows.length) { $('empty').hidden = false; status('No crops match this queue. Change the filter to continue.'); }
  await saveSession();
}
async function exportDialog() {
  if (!ensureIdle()) return;
  await flushNote(); updateProgress();
  const count = info.counts;
  $('export-summary').textContent = `${count.reviewed.toLocaleString()} approved · ${count.pending.toLocaleString()} unreviewed · ${count.rejected.toLocaleString()} excluded`;
  $('output-path').textContent = info.output;
  $('export-dialog').showModal();
}
async function pollExport() {
  const job = await request('/api/export'); info.export = job;
  if (job.status === 'running') {
    $('export-status').textContent = `Exporting D · ${job.completed.toLocaleString()} / ${job.total.toLocaleString()}`;
    exportTimer = setTimeout(guard(pollExport), 1500);
  } else if (job.status === 'complete') {
    const later = job.currentRevision !== job.revision ? ' · newer edits need export' : '';
    $('export-status').textContent = `D exported · ${job.total.toLocaleString()} crops · ${job.dataset_status}${later}`;
    $('export-status').title = job.output;
  } else if (job.status === 'error') { $('export-status').textContent = 'D export failed'; error(job.error); }
  controls();
}

$('queue-list').addEventListener('scroll', renderQueue);
$('queue-list').addEventListener('click', guard(event => { const button = event.target.closest('[data-id]'); if (button) return show(button.dataset.id); }));
$('annotation-list').addEventListener('click', event => { const button = event.target.closest('[data-id]'); if (button) choose(button.dataset.id); });
$('annotation-list').addEventListener('dblclick', guard(event => { const button = event.target.closest('[data-id]'); if (button) { choose(button.dataset.id); return startEdit(); } }));
$('previous').onclick = guard(() => navigate(-1)); $('next').onclick = guard(() => navigate(1));
$('next-pending').onclick = guard(() => navigate(1, true));
$('approve').onclick = guard(() => decide('reviewed')); $('exclude').onclick = guard(() => decide('rejected'));
$('pending').onclick = guard(() => decide('pending', false));
$('select-tool').onclick = () => setTool('select'); $('draw-tool').onclick = () => setTool('draw');
$('edit-tool').onclick = guard(startEdit); $('brush-tool').onclick = () => setTool('brush'); $('erase-tool').onclick = () => setTool('erase');
$('damage-class').onclick = () => setClass(0); $('ignore-class').onclick = () => setClass(255);
$('brush-size').oninput = () => resizeBrush(0);
$('undo').onclick = guard(() => history('undo')); $('redo').onclick = guard(() => history('redo'));
$('delete').onclick = guard(removeSelected); $('apply').onclick = guard(applyTransaction); $('cancel').onclick = cancelTransaction;
$('fit').onclick = () => fit(); $('fit-selected').onclick = () => fit(true);
$('display').onchange = render; $('opacity').oninput = render;
$('toggle-overlay').onclick = () => { hiddenLabels = !hiddenLabels; $('toggle-overlay').firstChild.textContent = hiddenLabels ? 'Show labels ' : 'Hide labels '; render(); };
$('compare').onchange = () => { $('original-stage').hidden = !$('compare').checked; render(); };
$('bridge').onchange = $('filter').onchange = guard(changeFilter);
$('search').oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(guard(changeFilter), 200); };
$('change-class').onclick = guard(async () => {
  if (edit) { edit.change(work => { work.classId = Number($('selected-class').value); }); controls(); render(); }
  else if (ensureIdle() && selected) await mutate({kind: 'class', id: selected, classId: Number($('selected-class').value)});
});
$('note').oninput = () => { noteDirty = true; clearTimeout(noteTimer); noteTimer = setTimeout(guard(flushNote), 650); status('Saving note…'); };
$('note').onblur = guard(flushNote);
$('restore').onclick = () => { if (ensureIdle()) $('restore-dialog').showModal(); };
$('confirm-restore').onclick = guard(async () => { $('restore-dialog').close(); await mutate({kind: 'restore'}); });
$('dismiss-error').onclick = () => { $('error').hidden = true; };
$('help').onclick = () => $('help-dialog').showModal();
$('export').onclick = guard(exportDialog);
$('start-export').onclick = guard(async () => {
  const mode = document.querySelector('input[name="export-mode"]:checked').value;
  info.export = await request('/api/export', {mode}); $('export-dialog').close(); controls(); await pollExport();
});
for (const button of document.querySelectorAll('[data-close]')) button.onclick = () => button.closest('dialog').close();
document.addEventListener('keydown', event => {
  if (event.target.closest('input,textarea,select,[contenteditable]') || document.querySelector('dialog[open]')) return;
  const key = event.key.toLowerCase(), historyAction = L3History.shortcut(event);
  if (historyAction) { event.preventDefault(); guard(history)(historyAction); return; }
  if (event.ctrlKey || event.metaKey) { if (key === 's') { event.preventDefault(); guard(flushNote)(); } return; }
  if (event.altKey || event.repeat) return;
  const actions = {
    arrowleft: () => navigate(-1), a: () => navigate(-1), arrowright: () => navigate(1), d: () => navigate(1),
    n: () => navigate(1, true), s: () => decide('reviewed'), z: () => decide('rejected'),
    w: () => setTool('draw'), e: startEdit, v: () => setTool('select'), b: () => setTool('brush'), x: () => setTool('erase'),
    '1': () => setClass(0), '2': () => setClass(255), enter: applyTransaction, escape: cancelTransaction,
    delete: removeSelected, f: () => fit(), m: () => fit(true), h: () => $('toggle-overlay').click(),
    '[': () => resizeBrush(-2), ']': () => resizeBrush(2), '?': () => $('help-dialog').showModal(),
    backspace: () => { if (draft) { L3History.undoVertex(draft); controls(); render(); } },
    tab: () => {
      if (!tile || transactionOpen()) return;
      const index = tile.annotations.findIndex(item => item.id === selected);
      choose(tile.annotations[(index + 1) % tile.annotations.length]?.id || null);
    }
  };
  if (actions[key]) { event.preventDefault(); guard(actions[key])(); }
});
window.addEventListener('beforeunload', event => {
  if (busy || noteDirty || transactionOpen()) { event.preventDefault(); event.returnValue = ''; }
});
new ResizeObserver(() => { render(); renderQueue(); }).observe($('stages'));
window.addEventListener('resize', renderQueue);

guard(async () => {
  info = await request('/api/info');
  $('source').textContent = info.source + '\\valid'; $('source').title = info.source;
  $('work-path').textContent = 'Autosave · ' + info.work; $('work-path').title = info.work;
  for (const bridge of [...new Set(info.rows.map(row => row.bridge))].sort()) $('bridge').add(new Option(bridge, bridge));
  const session = info.session || {};
  $('bridge').value = session.bridge || ''; $('filter').value = session.filter || 'all'; $('search').value = session.search || '';
  filterRows(); updateProgress();
  const active = rows.find(row => row.id === session.active) || rows.find(row => row.status === 'pending') || rows[0];
  if (active) await show(active.id);
  else { $('empty').hidden = false; status('No crops match this queue. Change the filter to continue.'); }
  if (info.export.status !== 'idle') await pollExport();
})();
})();
