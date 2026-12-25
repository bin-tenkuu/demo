<script setup>
import {computed, onMounted, onUnmounted, reactive, ref} from 'vue'
import {useRouter} from 'vue-router'
import RunAllModal from '../components/RunAllModal.vue'

const router = useRouter()

const NODE_W = 280
const HEADER_H = 30
const IN_ROW_H = 20
const OUT_PANE_W = 100
const COL_GAP = 110
const ROW_GAP = 24
const PAD = 40

const timeTypes = ['year', 'month', 'day', 'hour', 'min15']

const nodes = ref([])
const edges = ref([])
const loading = ref(false)
const error = ref('')
const scale = ref(1)
const selectedId = ref('')
const timeType = ref('day')
const showRunModal = ref(false)
const runValues = ref({})
const runResults = ref({})
const excludedFormulaIds = ref([])
const excludedArgIdsByFormula = reactive(new Map())
const contextMenu = ref({visible: false, x: 0, y: 0, node: null})

function isExcluded(formulaId) {
  return excludedFormulaIds.value.includes(String(formulaId))
}

const skipFormulaIds = computed(() => {
  const ids = new Set()
  for (const argIds of excludedArgIdsByFormula.values()) {
    for (const id of argIds) ids.add(id)
  }
  return [...ids]
})

const visibleNodes = computed(() => nodes.value.filter((n) => !isExcluded(n.formulaId)))

function syncExcludedArgIds() {
  for (const key of excludedFormulaIds.value) {
    const argIds = excludedArgIdsByFormula.get(key) ?? new Set()
    for (const node of nodes.value) {
      if (String(node.formulaId) === key && node.argId != null) {
        argIds.add(Number(node.argId))
      }
    }
    excludedArgIdsByFormula.set(key, argIds)
  }
}

function excludedLabel(key) {
  const node = nodes.value.find((n) => String(n.formulaId) === key)
  return node ? `${truncate(node.description, 14)} #${key}` : `公式 #${key}`
}

function restoreFormula(key) {
  excludedFormulaIds.value = excludedFormulaIds.value.filter((id) => id !== key)
  excludedArgIdsByFormula.delete(key)
  closeContextMenu()
}

function restoreAll() {
  excludedFormulaIds.value = []
  excludedArgIdsByFormula.clear()
  closeContextMenu()
}

function toggleExcludeFormula(node) {
  if (!node) return
  const key = String(node.formulaId)
  if (isExcluded(key)) {
    restoreFormula(key)
    return
  }
  syncExcludedArgIds()
  const argIds = excludedArgIdsByFormula.get(key) ?? new Set()
  for (const n of nodes.value) {
    if (String(n.formulaId) === key && n.argId != null) {
      argIds.add(Number(n.argId))
    }
  }
  excludedArgIdsByFormula.set(key, argIds)
  if (!excludedFormulaIds.value.includes(key)) {
    excludedFormulaIds.value = [...excludedFormulaIds.value, key]
  }
  if (selectedNode.value && String(selectedNode.value.formulaId) === key) {
    selectedId.value = ''
  }
  closeContextMenu()
}

function openContextMenu(event, node) {
  contextMenu.value = {
    visible: true,
    x: Math.min(event.clientX, window.innerWidth - 200),
    y: Math.min(event.clientY, window.innerHeight - 100),
    node,
  }
}

function closeContextMenu() {
  if (contextMenu.value.visible) {
    contextMenu.value = {visible: false, x: 0, y: 0, node: null}
  }
}

function onKeydown(event) {
  if (event.key === 'Escape') closeContextMenu()
}

async function load() {
  loading.value = true
  error.value = ''
  runValues.value = {}
  runResults.value = {}
  closeContextMenu()
  try {
    const res = await fetch(`/api/DefineFormula/graph?timeType=${encodeURIComponent(timeType.value)}`)
    const body = await res.json()
    if (!res.ok) throw new Error(body?.message || `请求失败 (${res.status})`)
    if (body?.code !== undefined && body.code !== 200) throw new Error(body.message || '请求失败')
    nodes.value = body?.data?.nodes ?? []
    edges.value = body?.data?.edges ?? []
    syncExcludedArgIds()
    if (selectedId.value && !visibleNodes.value.some((n) => n.id === selectedId.value)) {
      selectedId.value = ''
    }
  } catch (e) {
    error.value = e.message
  } finally {
    loading.value = false
  }
}

function openRunAll() {
  showRunModal.value = true
}

function onRunDone(data) {
  runValues.value = data?.valueCache ?? {}
  runResults.value = data?.resultCache ?? {}
}

function hasValue(key) {
  return key != null && Object.prototype.hasOwnProperty.call(runValues.value, key)
}

function runResult(node) {
  if (node?.argId == null) return null
  const results = runResults.value
  if (!Object.prototype.hasOwnProperty.call(results, node.argId)) return null
  return Boolean(results[node.argId])
}

function resultLabel(result) {
  if (result === null) return '未运行'
  return result ? '运行成功' : '运行失败'
}

function formatValue(value) {
  if (typeof value !== 'number') return String(value ?? '')
  if (Number.isInteger(value)) return String(value)
  return value.toFixed(4).replace(/0+$/, '').replace(/\.$/, '')
}

function inputCount(node) {
  return Math.max((node.inKeys ?? []).length, 1)
}

function nodeHeight(node) {
  return Math.max(72, HEADER_H + inputCount(node) * IN_ROW_H + 12)
}

function inputRowY(node, index) {
  const idx = Math.max(0, Math.min(index ?? 0, inputCount(node) - 1))
  return node.y + HEADER_H + idx * IN_ROW_H + IN_ROW_H / 2 + 2
}

function outputPortY(node) {
  return node.y + HEADER_H + (node.h - HEADER_H) / 2
}

const layoutEdges = computed(() => {
  const visibleIds = new Set(visibleNodes.value.map((n) => n.id))
  return edges.value.filter((e) => visibleIds.has(e.from) && visibleIds.has(e.to))
})

const layout = computed(() => {
  const nodeMap = new Map(visibleNodes.value.map((n) => [n.id, n]))
  const incoming = new Map()
  for (const edge of layoutEdges.value) {
    if (!nodeMap.has(edge.from) || !nodeMap.has(edge.to)) continue
    if (!incoming.has(edge.to)) incoming.set(edge.to, [])
    incoming.get(edge.to).push(edge)
  }

  // 计算列（层）：从左到右，输入在左，输出在右；遇到环路时忽略回边
  const layerMemo = new Map()
  function getLayer(id, stack) {
    if (layerMemo.has(id)) return layerMemo.get(id)
    if (stack.has(id)) return 0
    stack.add(id)
    let layer = 0
    for (const edge of incoming.get(id) ?? []) {
      if (edge.from === id) continue
      layer = Math.max(layer, getLayer(edge.from, stack) + 1)
    }
    stack.delete(id)
    layerMemo.set(id, layer)
    return layer
  }
  for (const node of visibleNodes.value) getLayer(node.id, new Set())

  const columns = new Map()
  for (const node of visibleNodes.value) {
    const layer = layerMemo.get(node.id) ?? 0
    if (!columns.has(layer)) columns.set(layer, [])
    columns.get(layer).push(node)
  }
  const layerKeys = [...columns.keys()].sort((a, b) => a - b)

  const positions = new Map()
  let maxBottom = 0
  let maxLayer = 0

  for (const layer of layerKeys) {
    maxLayer = Math.max(maxLayer, layer)
    const col = columns.get(layer)
    const x = PAD + layer * (NODE_W + COL_GAP)
    const desired = new Map()
    for (const node of col) {
      const centers = []
      for (const edge of incoming.get(node.id) ?? []) {
        const from = positions.get(edge.from)
        if (from) centers.push(outputPortY(from))
      }
      desired.set(node.id, centers.length ? centers.reduce((a, b) => a + b, 0) / centers.length : null)
    }
    col.sort((a, b) => {
      const da = desired.get(a.id)
      const db = desired.get(b.id)
      if (da === null && db === null) {
        return String(a.outKey ?? a.id).localeCompare(String(b.outKey ?? b.id))
      }
      if (da === null) return 1
      if (db === null) return -1
      return da - db
    })

    let cursor = PAD
    for (const node of col) {
      const h = nodeHeight(node)
      const center = desired.get(node.id)
      const top = center === null ? cursor : Math.max(cursor, center - h / 2)
      positions.set(node.id, {x, y: top, w: NODE_W, h})
      cursor = top + h + ROW_GAP
      maxBottom = Math.max(maxBottom, top + h)
    }
  }

  const width = PAD * 2 + (maxLayer + 1) * NODE_W + maxLayer * COL_GAP
  const height = Math.max(maxBottom + PAD, PAD * 2 + 60)

  const positionedNodes = visibleNodes.value.map((node) => ({...node, ...positions.get(node.id)}))
  const posMap = new Map(positionedNodes.map((n) => [n.id, n]))

  const routedEdges = []
  layoutEdges.value.forEach((edge, edgeIndex) => {
    const from = posMap.get(edge.from)
    const to = posMap.get(edge.to)
    if (!from || !to) return
    const x1 = from.x + from.w
    const y1 = outputPortY(from)
    const x2 = to.x
    const y2 = inputRowY(to, edge.index)
    const dx = Math.max(50, Math.abs(x2 - x1) * 0.45)
    routedEdges.push({
      ...edge,
      key: `${edge.from}->${edge.to}-${edge.index ?? 0}-${edgeIndex}`,
      d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`,
    })
  })

  return {nodes: positionedNodes, edges: routedEdges, width, height}
})

const selectedNode = computed(() => visibleNodes.value.find((n) => n.id === selectedId.value) ?? null)

const highlighted = computed(() => {
  if (!selectedId.value) return null
  const nodeIds = new Set([selectedId.value])
  const edgeKeys = new Set()
  for (const edge of layout.value.edges) {
    if (edge.from === selectedId.value || edge.to === selectedId.value) {
      nodeIds.add(edge.from)
      nodeIds.add(edge.to)
      edgeKeys.add(edge.key)
    }
  }
  return {nodeIds, edgeKeys}
})

function isNodeActive(id) {
  return !highlighted.value || highlighted.value.nodeIds.has(id)
}

function isEdgeActive(edge) {
  return !highlighted.value || highlighted.value.edgeKeys.has(edge.key)
}

function selectNode(node) {
  selectedId.value = selectedId.value === node.id ? '' : node.id
}

function truncate(text, max) {
  const value = String(text ?? '')
  return value.length > max ? `${value.slice(0, max - 1)}…` : value
}

function zoom(delta) {
  scale.value = Math.min(2, Math.max(0.4, Number((scale.value + delta).toFixed(2))))
}

function resetZoom() {
  scale.value = 1
}

function backToDefine() {
  router.push({ name: 'formula-define' })
}

onMounted(() => {
  load()
  window.addEventListener('click', closeContextMenu)
  window.addEventListener('keydown', onKeydown)
})

onUnmounted(() => {
  window.removeEventListener('click', closeContextMenu)
  window.removeEventListener('keydown', onKeydown)
})
</script>

<template>
  <div class="card graph-page">
    <div class="toolbar">
      <button @click="backToDefine">返回公式定义</button>
      <h2 style="margin: 0">公式参数绑定关系图</h2>
      <span class="muted" style="margin-left: auto">节点左侧为输入 Key，右侧为输出 Key，连线表示公式间的输出/输入依赖</span>
    </div>
    <div class="toolbar">
      <label>
        时间尺度
        <select v-model="timeType" :disabled="loading" @change="load">
          <option v-for="type in timeTypes" :key="type" :value="type">{{ type }}</option>
        </select>
      </label>
      <button :disabled="loading" @click="load">刷新</button>
      <button :disabled="loading || visibleNodes.length === 0" @click="openRunAll">运行全部</button>
      <button :disabled="scale <= 0.4" @click="zoom(-0.1)">缩小</button>
      <button :disabled="scale >= 2" @click="zoom(0.1)">放大</button>
      <button @click="resetZoom">重置缩放</button>
      <span class="muted">当前缩放 {{ Math.round(scale * 100) }}%</span>
      <span class="muted">共 {{ visibleNodes.length }} 个公式节点，{{ layoutEdges.length }} 条连线</span>
    </div>
    <div v-if="excludedFormulaIds.length" class="toolbar excluded-bar">
      <span class="muted">已排除公式（右键公式框可排除同类公式）：</span>
      <span v-for="key in excludedFormulaIds" :key="key" class="excluded-chip">
        {{ excludedLabel(key) }}
        <button class="chip-close" :title="'恢复 ' + excludedLabel(key)" @click="restoreFormula(key)">×</button>
      </span>
      <button @click="restoreAll">全部恢复</button>
    </div>

    <p v-if="error" class="error">{{ error }}</p>
    <p v-if="loading" class="muted">加载中...</p>

    <div v-else-if="nodes.length === 0" class="muted">暂无公式参数绑定数据</div>
    <div v-else-if="visibleNodes.length === 0" class="muted">所有公式已排除，请恢复后再查看或运行</div>

    <div v-else class="graph-layout">
      <div class="graph-scroll">
        <svg
          :width="layout.width * scale"
          :height="layout.height * scale"
          :viewBox="`0 0 ${layout.width} ${layout.height}`"
          class="graph-svg"
        >
          <defs>
            <marker
              id="arrow"
              viewBox="0 0 10 10"
              refX="9"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M 0 0 L 10 5 L 0 10 z" fill="#9ca3af" />
            </marker>
            <marker
              id="arrow-active"
              viewBox="0 0 10 10"
              refX="9"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M 0 0 L 10 5 L 0 10 z" fill="#4f46e5" />
            </marker>
          </defs>

          <g
            v-for="edge in layout.edges"
            :key="edge.key"
            class="edge"
            :opacity="isEdgeActive(edge) ? 1 : 0.2"
          >
            <path
              :d="edge.d"
              fill="none"
              :stroke="highlighted?.edgeKeys.has(edge.key) ? '#4f46e5' : '#9ca3af'"
              stroke-width="1.5"
              :marker-end="highlighted?.edgeKeys.has(edge.key) ? 'url(#arrow-active)' : 'url(#arrow)'"
            />
          </g>

          <g
            v-for="node in layout.nodes"
            :key="node.id"
            class="node"
            :class="{
              selected: selectedId === node.id,
              'run-ok': runResult(node) === true,
              'run-fail': runResult(node) === false,
            }"
            :opacity="isNodeActive(node.id) ? 1 : 0.25"
            @contextmenu.prevent="openContextMenu($event, node)"
            @click="selectNode(node)"
          >
            <title>{{ node.description }}（公式 #{{ node.formulaId }}）</title>
            <rect :x="node.x" :y="node.y" :width="node.w" :height="node.h" rx="8" stroke-width="1.5" />
            <line
              :x1="node.x"
              :x2="node.x + node.w"
              :y1="node.y + HEADER_H"
              :y2="node.y + HEADER_H"
              class="divider"
            />
            <line
              :x1="node.x + node.w - OUT_PANE_W"
              :x2="node.x + node.w - OUT_PANE_W"
              :y1="node.y + HEADER_H"
              :y2="node.y + node.h"
              class="divider"
            />
            <text :x="node.x + 10" :y="node.y + 20" class="node-title">
              {{ truncate(node.description, 14) }}
                <tspan class="node-sub"> #{{ node.formulaId }}</tspan>
            </text>
            <text
              v-if="runResult(node) !== null"
              :x="node.x + node.w - 8"
              :y="node.y + 20"
              text-anchor="end"
              class="run-badge"
              :class="runResult(node) ? 'run-ok' : 'run-fail'"
            >
              {{ resultLabel(runResult(node)) }}
            </text>

            <template v-if="(node.inKeys ?? []).length > 0">
              <g v-for="(key, idx) in node.inKeys" :key="idx">
                <text :x="node.x + 10" :y="inputRowY(node, idx) + 4" class="in-line">
                  {{ truncate(key || '未绑定', 16) }}
                </text>
                <text
                  v-if="hasValue(key)"
                  :x="node.x + node.w - OUT_PANE_W - 8"
                  :y="inputRowY(node, idx) + 4"
                  text-anchor="end"
                  class="in-value"
                >
                  {{ formatValue(runValues[key]) }}
                </text>
                <circle
                  :cx="node.x"
                  :cy="inputRowY(node, idx)"
                  r="3"
                  class="port"
                />
              </g>
            </template>
            <text v-else :x="node.x + 10" :y="node.y + HEADER_H + 18" class="node-sub">
              无输入参数
            </text>

            <text
              :x="node.x + node.w - 10"
              :y="outputPortY(node) - 12"
              text-anchor="end"
              class="out-label"
            >
              输出
            </text>
            <text
              :x="node.x + node.w - 10"
              :y="outputPortY(node) + 2"
              text-anchor="end"
              class="out-key"
            >
              {{ truncate(node.outKey || '未绑定', 12) }}
            </text>
            <text
              v-if="hasValue(node.outKey)"
              :x="node.x + node.w - 10"
              :y="outputPortY(node) + 18"
              text-anchor="end"
              class="out-value"
            >
              {{ formatValue(runValues[node.outKey]) }}
            </text>
            <circle
              :cx="node.x + node.w"
              :cy="outputPortY(node)"
              r="3"
              class="port"
            />
          </g>
        </svg>
      </div>

      <aside v-if="selectedNode" class="detail">
        <h3>公式节点详情</h3>
        <div class="detail-row"><span>公式</span>#{{ selectedNode.formulaId }} {{ selectedNode.description }}</div>
        <div class="detail-row"><span>绑定 ID</span>{{ selectedNode.argId }}</div>
        <div class="detail-row"><span>参数数量</span>{{ selectedNode.argCount }}</div>
        <div class="detail-row"><span>输出 Key</span>{{ selectedNode.outKey || '未绑定' }}</div>
        <div class="detail-row">
          <span>输出值</span>
          {{ hasValue(selectedNode.outKey) ? formatValue(runValues[selectedNode.outKey]) : '-' }}
        </div>
        <div class="detail-row">
          <span>运行结果</span>
          {{ resultLabel(runResult(selectedNode)) }}
        </div>
        <div class="detail-row">
          <span>输入 Key</span>
          <ul class="detail-list">
            <li v-for="(key, idx) in selectedNode.inKeys" :key="idx">
              {{ key || '未绑定' }}<template v-if="hasValue(key)"> = {{ formatValue(runValues[key]) }}</template>
            </li>
          </ul>
        </div>
        <button @click="selectedId = ''">取消选中</button>
      </aside>
    </div>
    <div
      v-if="contextMenu.visible"
      class="context-menu"
      :style="{ left: contextMenu.x + 'px', top: contextMenu.y + 'px' }"
      @click.stop
      @contextmenu.prevent
    >
      <div class="context-menu-title">
        {{ truncate(contextMenu.node?.description, 18) }} #{{ contextMenu.node?.formulaId }}
      </div>
      <button @click="toggleExcludeFormula(contextMenu.node)">
        {{ isExcluded(contextMenu.node?.formulaId) ? '取消排除同类公式' : '排除同类公式' }}
      </button>
    </div>
    <RunAllModal
      :visible="showRunModal"
      :initial-time-type="timeType"
      :skip-formula-ids="skipFormulaIds"
      @close="showRunModal = false"
      @done="onRunDone"
    />
  </div>
</template>

<style scoped>
.graph-page {
  display: flex;
  flex-direction: column;
  height: calc(100vh - 105px);
  margin-bottom: 0;
}

.excluded-bar {
  gap: 8px;
}

.excluded-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border: 1px solid #fecaca;
  border-radius: 999px;
  background: #fef2f2;
  color: #b91c1c;
  font-size: 12px;
}

.chip-close {
  padding: 0 4px;
  border: none;
  background: transparent;
  color: #b91c1c;
  font-size: 14px;
  line-height: 1;
}

.chip-close:hover:not(:disabled) {
  background: transparent;
  color: #dc2626;
}

.context-menu {
  position: fixed;
  z-index: 200;
  min-width: 180px;
  padding: 6px;
  border: 1px solid #e5e7eb;
  border-radius: 8px;
  background: #fff;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.12);
}

.context-menu-title {
  padding: 4px 8px 8px;
  color: #6b7280;
  font-size: 12px;
  border-bottom: 1px solid #f3f4f6;
  margin-bottom: 6px;
}

.context-menu button {
  display: block;
  width: 100%;
  text-align: left;
  border: none;
}

.graph-layout {
  display: flex;
  gap: 16px;
  align-items: flex-start;
  flex: 1;
  min-height: 0;
}

.graph-scroll {
  flex: 1;
  min-width: 0;
  overflow: auto;
  border: 1px solid #e5e7eb;
  border-radius: 8px;
  background: #fafafa;
  height: 100%;
}

.graph-svg {
  display: block;
}

.node {
  cursor: pointer;
}

.node rect {
  fill: #fffbeb;
  stroke: #d97706;
  transition: filter 0.15s;
}

.node:hover rect {
  filter: brightness(0.97);
}

.node.selected rect {
  stroke: #4f46e5;
  stroke-width: 2.5;
  filter: drop-shadow(0 0 4px rgba(79, 70, 229, 0.5));
}

.node.run-ok rect {
  stroke: #10b981;
  fill: #f0fdf4;
}

.node.run-fail rect {
  stroke: #ef4444;
  fill: #fef2f2;
}

.run-badge {
  font-size: 10px;
  font-weight: 600;
}

.run-badge.run-ok {
  fill: #059669;
}

.run-badge.run-fail {
  fill: #dc2626;
}

.divider {
  stroke: #f3e0b5;
  stroke-width: 1;
}

.node-title {
  font-size: 12px;
  font-weight: 600;
  fill: #111827;
}

.node-sub {
  font-size: 10px;
  font-weight: 400;
  fill: #9ca3af;
}

.in-line {
  font-size: 11px;
  fill: #1f2937;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

.in-value {
  font-size: 11px;
  fill: #059669;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

.arg-tag {
  fill: #b45309;
  font-size: 10px;
}

.out-label {
  font-size: 10px;
  fill: #9ca3af;
}

.out-key {
  font-size: 12px;
  font-weight: 600;
  fill: #1d4ed8;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

.out-value {
  font-size: 12px;
  font-weight: 600;
  fill: #059669;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

.port {
  fill: #fff;
  stroke: #d97706;
  stroke-width: 1.5;
}

.detail {
  flex: 0 0 280px;
  border: 1px solid #e5e7eb;
  border-radius: 8px;
  padding: 16px;
  text-align: left;
  background: #fff;
}

.detail h3 {
  margin: 0 0 12px;
  font-size: 15px;
  color: #213547;
}

.detail-row {
  font-size: 13px;
  color: #111827;
  margin-bottom: 8px;
  word-break: break-word;
}

.detail-row > span {
  display: inline-block;
  width: 76px;
  color: #6b7280;
  vertical-align: top;
}

.detail-list {
  display: inline-block;
  margin: 0;
  padding-left: 16px;
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
</style>
