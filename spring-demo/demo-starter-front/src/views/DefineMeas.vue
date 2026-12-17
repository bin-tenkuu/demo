<script setup>
import {computed, onMounted, reactive, ref} from 'vue'
import DateTimePicker from '../components/DateTimePicker.vue'

const timeTypes = ['year', 'month', 'day', 'hour', 'min15']

const query = reactive({
  measKey: '',
  timeType: '',
  name: '',
  tableNo: '',
  columnNo: '',
  rawKey: '',
})

const list = ref([])
const pageInfo = reactive({ current: 1, size: 10, pages: 0, total: 0 })
const loading = ref(false)
const saving = ref(false)
const error = ref('')

const editing = ref(false)
const showModal = ref(false)
const form = reactive(emptyForm())

function emptyForm() {
  return {
    measKey: '',
    timeType: 'day',
    name: '',
    tableNo: null,
    columnNo: null,
    rawKey: '',
    otherMeas: false,
    historyTableName: '',
    historyValueName: '',
    historyQualityName: '',
    historyTimeName: '',
    historyIdName: '',
  }
}

async function post(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const text = await res.text()
  let data = null
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = null
    }
  }
  if (!res.ok) {
    throw new Error(data?.message || data?.error || `请求失败 (${res.status})`)
  }
  if (data && data.code !== undefined && data.code !== 200) {
    throw new Error(data.message || '请求失败')
  }
  return data
}

function buildQueryPayload() {
  const payload = {
    page: pageInfo.current,
    size: pageInfo.size,
  }
  for (const key of ['measKey', 'timeType', 'name', 'rawKey']) {
    if (query[key] !== '') payload[key] = query[key]
  }
  for (const key of ['tableNo', 'columnNo']) {
    if (query[key] !== '' && query[key] !== null) payload[key] = Number(query[key])
  }
  return payload
}

async function load(page = pageInfo.current) {
  loading.value = true
  error.value = ''
  try {
    pageInfo.current = page
    const body = await post('/api/DefineMeas/page', buildQueryPayload())
    list.value = body?.data ?? []
    if (body?.page) {
      pageInfo.current = body.page.currentPage
      pageInfo.size = body.page.pageSize
      pageInfo.pages = body.page.totalPage
      pageInfo.total = body.page.totalCount
    }
  } catch (e) {
    error.value = e.message
  } finally {
    loading.value = false
  }
}

function search() {
  return load(1)
}

function resetQuery() {
  query.measKey = ''
  query.timeType = ''
  query.name = ''
  query.tableNo = ''
  query.columnNo = ''
  query.rawKey = ''
  return search()
}

function openCreate() {
  Object.assign(form, emptyForm())
  editing.value = false
  error.value = ''
  showModal.value = true
}

function openEdit(item) {
  Object.assign(form, emptyForm(), item)
  editing.value = true
  error.value = ''
  showModal.value = true
}

function closeModal() {
  showModal.value = false
  editing.value = false
  error.value = ''
}

function buildFormPayload() {
  return {
    measKey: form.measKey,
    timeType: form.timeType,
    name: form.name || null,
    tableNo: form.tableNo === '' || form.tableNo === null ? null : Number(form.tableNo),
    columnNo: form.columnNo === '' || form.columnNo === null ? null : Number(form.columnNo),
    rawKey: form.rawKey || null,
    otherMeas: !!form.otherMeas,
    historyTableName: form.historyTableName,
    historyValueName: form.historyValueName,
    historyQualityName: form.historyQualityName || null,
    historyTimeName: form.historyTimeName,
    historyIdName: form.historyIdName || null,
  }
}

async function insert() {
  saving.value = true
  error.value = ''
  try {
    await post('/api/DefineMeas/insert', buildFormPayload())
    closeModal()
    await load(1)
  } catch (e) {
    error.value = e.message
  } finally {
    saving.value = false
  }
}

async function updateByIdAndType() {
  saving.value = true
  error.value = ''
  try {
    await post('/api/DefineMeas/updateByIdAndType', buildFormPayload())
    closeModal()
    await load()
  } catch (e) {
    error.value = e.message
  } finally {
    saving.value = false
  }
}

async function updateById() {
  saving.value = true
  error.value = ''
  try {
    await post('/api/DefineMeas/updateById', buildFormPayload())
    closeModal()
    await load()
  } catch (e) {
    error.value = e.message
  } finally {
    saving.value = false
  }
}

async function deleteByIdAndType(item) {
  if (!window.confirm(`确定删除 ${item.measKey} (${item.timeType}) 吗？`)) return
  error.value = ''
  try {
    await post('/api/DefineMeas/deleteByIdAndType', {
      measKey: item.measKey,
      timeType: item.timeType,
    })
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function deleteById(item) {
  if (!window.confirm(`确定删除 ${item.measKey} 的全部时间类型吗？`)) return
  error.value = ''
  try {
    await post('/api/DefineMeas/deleteById', { measKey: item.measKey })
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function get(url, params) {
  const qs = new URLSearchParams(params).toString()
  const res = await fetch(`${url}?${qs}`)
  const text = await res.text()
  let data = null
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = null
    }
  }
  if (!res.ok) {
    throw new Error(data?.message || data?.error || `请求失败 (${res.status})`)
  }
  if (data && data.code !== undefined && data.code !== 200) {
    throw new Error(data.message || '请求失败')
  }
  return data
}

const showDataModal = ref(false)
const dataItem = ref(null)
const dataForm = reactive({ timeType: 'day', start: '', end: '' })
const dataLoading = ref(false)
const dataError = ref('')
const chartData = ref(null)

function toInputTime(date) {
  const pad = (n) => String(n).padStart(2, '0')
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
}

function defaultRange(timeType) {
  const end = new Date()
  const start = new Date(end)
  if (timeType === 'year') start.setFullYear(start.getFullYear() - 1)
  else if (timeType === 'month') start.setMonth(start.getMonth() - 1)
  else if (timeType === 'day') start.setDate(start.getDate() - 1)
  else if (timeType === 'hour') start.setHours(start.getHours() - 1)
  else start.setHours(start.getHours() - 6)
  return { start: toInputTime(start), end: toInputTime(end) }
}

function openData(item) {
  dataItem.value = item
  dataForm.timeType = item.timeType
  const range = defaultRange(item.timeType)
  dataForm.start = range.start
  dataForm.end = range.end
  chartData.value = null
  dataError.value = ''
  showDataModal.value = true
}

function closeDataModal() {
  showDataModal.value = false
  dataItem.value = null
  dataError.value = ''
  dataLoading.value = false
}

async function loadChart() {
  if (!dataItem.value) return
  if (!dataForm.start || !dataForm.end) {
    dataError.value = '请选择开始时间和结束时间'
    return
  }
  if (dataForm.start > dataForm.end) {
    dataError.value = '开始时间不能晚于结束时间'
    return
  }
  dataLoading.value = true
  dataError.value = ''
  try {
    const body = await get('/api/DefineMeas/listByTime', {
      measKey: dataItem.value.measKey,
      timeType: dataForm.timeType,
      start: dataForm.start,
      end: dataForm.end,
    })
    chartData.value = body?.data ?? null
  } catch (e) {
    chartData.value = null
    dataError.value = e.message
  } finally {
    dataLoading.value = false
  }
}

const chartWidth = 720
const chartHeight = 320
const chartPad = { left: 56, right: 20, top: 20, bottom: 48 }

const chart = computed(() => {
  const data = chartData.value
  if (!data || !Array.isArray(data.xs) || data.xs.length === 0) return null
  const xs = data.xs
  const series = (data.labels ?? []).map((label) => ({
    name: label.name,
    values: (label.data ?? []).map((v) => (v === null || v === undefined ? null : Number(v))),
  }))
  const allValues = series.flatMap((s) => s.values).filter((v) => v !== null && Number.isFinite(v))
  if (allValues.length === 0) return null
  let min = Math.min(...allValues)
  let max = Math.max(...allValues)
  if (min === max) {
    min -= 1
    max += 1
  }
  const plotW = chartWidth - chartPad.left - chartPad.right
  const plotH = chartHeight - chartPad.top - chartPad.bottom
  const xAt = (i) => chartPad.left + (xs.length === 1 ? plotW / 2 : (i / (xs.length - 1)) * plotW)
  const yAt = (v) => chartPad.top + (1 - (v - min) / (max - min)) * plotH
  const ticks = Array.from({ length: 5 }, (_, i) => {
    const value = min + ((max - min) * i) / 4
    return { value, y: yAt(value) }
  })
  const xLabels = (() => {
    if (xs.length <= 8) return xs.map((label, i) => ({ label, x: xAt(i) }))
    const step = Math.ceil((xs.length - 1) / 7)
    const result = []
    for (let i = 0; i < xs.length; i += step) result.push({ label: xs[i], x: xAt(i) })
    const last = { label: xs[xs.length - 1], x: xAt(xs.length - 1) }
    if (result[result.length - 1].x !== last.x) result.push(last)
    return result
  })()
  const lines = series.map((s) => {
    const segments = []
    let current = []
    s.values.forEach((v, i) => {
      if (v === null || !Number.isFinite(v)) {
        if (current.length) segments.push(current)
        current = []
      } else {
        current.push({ x: xAt(i), y: yAt(v), value: v, label: xs[i] })
      }
    })
    if (current.length) segments.push(current)
    return { name: s.name, segments }
  })
  return { xs, ticks, xLabels, lines, plotW, plotH, plotLeft: chartPad.left, plotTop: chartPad.top }
})

function formatValue(v) {
  if (Math.abs(v) >= 1000 || Math.abs(v) < 0.01) return v.toExponential(2)
  return Number(v.toFixed(3))
}

onMounted(() => load(1))
</script>

<template>
  <div class="card meas-page">
    <div class="toolbar">
      <h2 style="margin: 0; margin-right: auto">测点定义</h2>
      <button class="primary" @click="openCreate">新增测点</button>
    </div>
    <div class="toolbar">
      <input v-model="query.measKey" placeholder="测点ID" />
      <select v-model="query.timeType">
        <option value="">全部时间类型</option>
        <option v-for="type in timeTypes" :key="type" :value="type">{{ type }}</option>
      </select>
      <input v-model="query.name" placeholder="名称" />
      <input v-model="query.tableNo" type="number" placeholder="表号" />
      <input v-model="query.columnNo" type="number" placeholder="列号" />
      <input v-model="query.rawKey" placeholder="原始Key" />
      <button class="primary" :disabled="loading" @click="search">查询</button>
      <button :disabled="loading" @click="resetQuery">重置</button>
      <button :disabled="loading" @click="load()">刷新</button>
    </div>

    <div v-if="error && !showModal" class="error">{{ error }}</div>

    <div class="table-wrap">
      <p v-if="loading" class="muted">加载中...</p>
      <table v-else>
        <thead>
          <tr>
            <th>测点ID</th>
            <th>时间类型</th>
            <th>名称</th>
            <th>表号</th>
            <th>列号</th>
            <th>原始Key</th>
            <th>采样表名</th>
            <th>采样值字段</th>
            <th>采样质量字段</th>
            <th>采样时间字段</th>
            <th>采样ID字段</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="item in list" :key="`${item.measKey}-${item.timeType}`">
            <td>{{ item.measKey }}</td>
            <td>{{ item.timeType }}</td>
            <td>{{ item.name }}</td>
            <td>{{ item.tableNo }}</td>
            <td>{{ item.columnNo }}</td>
            <td>{{ item.rawKey }}</td>
            <td>{{ item.historyTableName }}</td>
            <td>{{ item.historyValueName }}</td>
            <td>{{ item.historyQualityName }}</td>
            <td>{{ item.historyTimeName }}</td>
            <td>{{ item.historyIdName }}</td>
            <td>
              <div class="row actions">
                <button @click="openData(item)">查看数据</button>
                <button @click="openEdit(item)">编辑</button>
                <button @click="deleteByIdAndType(item)">删除本类型</button>
                <button @click="deleteById(item)">删除全部</button>
              </div>
            </td>
          </tr>
          <tr v-if="list.length === 0">
            <td colspan="12" class="muted">暂无数据</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="toolbar" style="margin-top: 16px">
      <button :disabled="loading || pageInfo.current <= 1" @click="load(pageInfo.current - 1)">
        上一页
      </button>
      <span class="muted">
        第 {{ pageInfo.current }} / {{ Math.max(pageInfo.pages, 1) }} 页，共 {{ pageInfo.total }} 条
      </span>
      <button
        :disabled="loading || pageInfo.current >= pageInfo.pages"
        @click="load(pageInfo.current + 1)"
      >
        下一页
      </button>
    </div>

    <div v-if="showModal" class="modal-mask" @click.self="closeModal">
      <div class="modal">
        <div class="modal-header">
          <h3>{{ editing ? '编辑测点' : '新增测点' }}</h3>
          <button @click="closeModal">关闭</button>
        </div>
        <div class="form-grid">
          <label>
            <span>测点ID *</span>
            <input v-model="form.measKey" placeholder="测点ID" :disabled="editing" />
          </label>
          <label>
            <span>时间类型 *</span>
            <select v-model="form.timeType" :disabled="editing">
              <option v-for="type in timeTypes" :key="type" :value="type">{{ type }}</option>
            </select>
          </label>
          <label>
            <span>名称</span>
            <input v-model="form.name" placeholder="名称" />
          </label>
          <label>
            <span>表号</span>
            <input v-model="form.tableNo" type="number" placeholder="表号" />
          </label>
          <label>
            <span>列号</span>
            <input v-model="form.columnNo" type="number" placeholder="列号" />
          </label>
          <label>
            <span>原始Key</span>
            <input v-model="form.rawKey" placeholder="原始Key" />
          </label>
          <label>
            <span>采样表名 *</span>
            <input v-model="form.historyTableName" placeholder="采样表名" />
          </label>
          <label>
            <span>采样值字段 *</span>
            <input v-model="form.historyValueName" placeholder="采样值字段" />
          </label>
          <label>
            <span>采样质量字段</span>
            <input v-model="form.historyQualityName" placeholder="采样质量字段" />
          </label>
          <label>
            <span>采样时间字段 *</span>
            <input v-model="form.historyTimeName" placeholder="采样时间字段" />
          </label>
          <label>
            <span>采样ID字段</span>
            <input v-model="form.historyIdName" placeholder="采样ID字段" />
          </label>
          <label class="checkbox-row">
            <input v-model="form.otherMeas" type="checkbox" />
            <span>其他测点</span>
          </label>
        </div>
        <div v-if="error" class="error">{{ error }}</div>
        <div class="toolbar modal-actions">
          <template v-if="!editing">
            <button class="primary" :disabled="saving" @click="insert">
              {{ saving ? '保存中...' : '确认新增' }}
            </button>
            <button :disabled="saving" @click="closeModal">取消</button>
          </template>
          <template v-else>
            <button class="primary" :disabled="saving" @click="updateByIdAndType">
              修改本时间类型
            </button>
            <button class="primary" :disabled="saving" @click="updateById">
              修改全部时间类型
            </button>
            <button :disabled="saving" @click="closeModal">取消</button>
          </template>
        </div>
      </div>
    </div>

    <div v-if="showDataModal" class="modal-mask" @click.self="closeDataModal">
      <div class="modal" style="width: 800px">
        <div class="modal-header">
          <h3>查看数据 - {{ dataItem?.measKey }}</h3>
          <button @click="closeDataModal">关闭</button>
        </div>
        <div class="toolbar">
          <DateTimePicker v-model="dataForm.start" />
          <span class="muted">至</span>
          <DateTimePicker v-model="dataForm.end" />
          <button class="primary" :disabled="dataLoading" @click="loadChart">
            {{ dataLoading ? '加载中...' : '确定' }}
          </button>
        </div>
        <div v-if="dataError" class="error">{{ dataError }}</div>
        <div v-if="chart" class="chart-wrap">
          <svg :viewBox="`0 0 ${chartWidth} ${chartHeight}`" class="chart-svg">
            <line
              v-for="tick in chart.ticks"
              :key="`grid-${tick.y}`"
              :x1="chart.plotLeft"
              :x2="chart.plotLeft + chart.plotW"
              :y1="tick.y"
              :y2="tick.y"
              stroke="#e5e7eb"
            />
            <text
              v-for="tick in chart.ticks"
              :key="`tick-${tick.y}`"
              :x="chart.plotLeft - 8"
              :y="tick.y + 4"
              text-anchor="end"
              font-size="11"
              fill="#6b7280"
            >
              {{ formatValue(tick.value) }}
            </text>
            <line
              :x1="chart.plotLeft"
              :x2="chart.plotLeft + chart.plotW"
              :y1="chart.plotTop"
              :y2="chart.plotTop + chart.plotH"
              stroke="#9ca3af"
            />
            <text
              v-for="xLabel in chart.xLabels"
              :key="`x-${xLabel.x}`"
              :x="xLabel.x"
              :y="chart.plotTop + chart.plotH + 18"
              text-anchor="middle"
              font-size="11"
              fill="#6b7280"
            >
              {{ xLabel.label }}
            </text>
            <g v-for="line in chart.lines" :key="line.name">
              <template v-for="(segment, si) in line.segments" :key="si">
                <polyline
                  v-if="segment.length > 1"
                  :points="segment.map((p) => `${p.x},${p.y}`).join(' ')"
                  fill="none"
                  stroke="#4f46e5"
                  stroke-width="2"
                />
                <circle
                  v-for="(p, pi) in segment"
                  :key="pi"
                  :cx="p.x"
                  :cy="p.y"
                  r="3"
                  fill="#4f46e5"
                >
                  <title>{{ p.label }}: {{ p.value }}</title>
                </circle>
              </template>
            </g>
          </svg>
        </div>
        <p v-else-if="!dataLoading && !dataError" class="muted">暂无数据</p>
      </div>
    </div>
  </div>
</template>

<style scoped>
.table-wrap {
  overflow-x: auto;
}

.actions {
  flex-wrap: nowrap;
}

.modal-mask {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.4);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  z-index: 100;
}

.modal {
  background: #fff;
  border-radius: 8px;
  padding: 20px;
  width: 720px;
  max-width: 100%;
  max-height: 90vh;
  overflow-y: auto;
  text-align: left;
}

.modal-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 16px;
}

.modal-header h3 {
  margin: 0;
  color: #213547;
  font-size: 16px;
}

.form-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 12px;
}

.form-grid label {
  display: flex;
  flex-direction: column;
  gap: 4px;
  color: #374151;
  font-size: 13px;
}

.form-grid .checkbox-row {
  flex-direction: row;
  align-items: center;
  align-self: end;
  padding-bottom: 8px;
  font-size: 14px;
}

.modal-actions {
  margin-top: 16px;
  margin-bottom: 0;
}

.chart-wrap {
  margin-top: 12px;
}

.chart-svg {
  width: 100%;
  height: auto;
  display: block;
}
</style>
