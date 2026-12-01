const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../code/labell3d/local.js'), 'utf8');
function section(start, end) {
  const offset = source.indexOf(start);
  assert.ok(offset >= 0);
  const limit = source.indexOf(end, offset);
  assert.ok(limit > offset);
  return source.slice(offset, limit);
}

test('only a completed prediction offers the benchmark download', async () => {
  const controls = new Map();
  function element(id) {
    if (!controls.has(id)) controls.set(id, { options: [], querySelector: () => ({}) });
    return controls.get(id);
  }
  element('pipeline-run').value = 'run';
  const run = { id: 'run', status: 'running', result: { datasets: {} } };
  const button = element('pipeline-benchmark-export');
  const link = { click() { this.clicked = true; } };
  const calls = [];
  const scope = vm.createContext({
    $: element, description: { runs: [run] }, L3Local: {}, syncDatasetPolicy() {},
    document: { createElement: () => link },
    api: async (route, args) => {
      calls.push([route, args.job]);
      return { name: 'BR-05-benchmark-submission.zip', url: '/asset/test' };
    },
  });
  vm.runInContext(section('function selectedRun()', 'async function revise('), scope);
  scope.updateDatasetChoices();
  assert.equal(button.hidden, true);
  run.status = 'complete';
  scope.updateDatasetChoices();
  assert.equal(button.hidden, true);
  run.result.prediction3d = { review: 'review.json' };
  scope.updateDatasetChoices();
  assert.equal(button.hidden, false);
  run.status = 'running';
  scope.updateDatasetChoices();
  assert.equal(button.hidden, true);
  run.status = 'complete';
  scope.updateDatasetChoices();
  vm.runInContext(section("$('pipeline-benchmark-export').onclick=", 'function legacyExport()'), scope);
  await button.onclick({ currentTarget: button });
  assert.deepEqual(calls, [['benchmark-export', 'run']]);
  assert.equal(link.download, 'BR-05-benchmark-submission.zip');
  assert.equal(link.href, '/asset/test');
  assert.equal(link.clicked, true);
  assert.equal(button.disabled, false);
});

test('opening a prediction skips authored-label surface and quality requests', async () => {
  const indicator = {};
  const scope = vm.createContext({
    selectedRun: () => ({ result: { prediction3d: {} } }),
    $: id => id === 'saved-run-indicator' ? indicator : {},
    activeRun: 'old-annotation-job', surfaces: ['old-surface'],
    app: () => ({ state: { scene: { setSurfaceMesh() {}, setEvidence() {} } }, drawAll() {} }),
    api() { throw new Error('Unexpected annotation request'); },
  });
  vm.runInContext(section('async function loadSurfaceList()', 'async function showSurface()'), scope);
  await scope.loadSurfaceList();
  assert.equal(indicator.hidden, true);
  assert.equal(scope.activeRun, '');
  assert.equal(scope.surfaces.length, 0);
});
