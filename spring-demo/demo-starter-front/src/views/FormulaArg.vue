<script setup>
import {computed, onMounted, reactive, ref} from 'vue'
import {useRoute, useRouter} from 'vue-router'
import SearchSelect from '../components/SearchSelect.vue'
import DateTimePicker from '../components/DateTimePicker.vue'

const route = useRoute()
const router = useRouter()
const inKeyKeys = Array.from({ length: 10 }, (_, i) => `inKey${i}`)
const timeTypes = ['year', 'month', 'day', 'hour', 'min15']

const formulaId = computed(() => route.params.formulaId)
const formulaDescription = computed(() => route.query.description || '')
const formula = ref(null)

function argLabel(idx) {
  const name = formula.value?.[`arg${idx}`]
  return name ? String(name) : `输入 Key ${idx}`
}

function argType(idx) {
  return Number(formula.value?.[`type${idx}`] ?? 0)
}

const argCount = ref(parseArgCount(route.query.argCount))
const queryTimeType = ref('')
const list = ref([])
const loading = ref(false)
const saving = ref(false)
const error = ref('')

const editing = ref(false)
const showModal = ref(false)
const form = reactive(emptyForm())
const outKeyOptions = ref([])
const inKeyOptions = ref([])
const optionsLoading = ref(false)
const measNameMap = reactive({})

function toSelectOptions(map) {
  return Object.entries(map ?? {}).map(([key, name]) => ({
    value: key,
    label: name ? `${name} (${key})` : key,
  }))
}

function measLabel(timeType, key) {
  if (key === null || key === undefined || key === '') return ''
  const name = measNameMap[timeType]?.[key]
  return name ? `${name} (${key})` : String(key)
}

function inKeyCellLabel(item, idx) {
  const value = item[`inKey${idx}`]
  if (argType(idx) === 0) return measLabel(item.timeType, value)
  return value
}

async function fetchMeasNameMap(timeType) {
  const body = await request(
    `/api/DefineMeas/measKyes?timeType=${encodeURIComponent(timeType)}&filter=false`,
  )
  measNameMap[timeType] = body?.data ?? {}
}

async function loadMeasNameMap() {
  await Promise.allSettled(timeTypes.map(fetchMeasNameMap))
}

const visibleInKeyIndices = computed(() => {
  const count = argCount.value ?? 0
  return Array.from({ length: Math.min(count, 10) }, (_, i) => i)
})

function parseArgCount(value) {
  if (value === undefined || value === null || value === '') return null
  const count = Number(value)
  if (!Number.isInteger(count) || count < 0) return null
  return Math.min(count, 10)
}

function emptyForm() {
  const data = {
    id: null,
    formulaId: null,
    timeType: 'day',
    outKey: '',
  }
  for (const key of inKeyKeys) data[key] = ''
  return data
}

async function request(url, options) {
  const res = await fetch(url, options)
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

function post(url, body) {
  return request(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

function inferArgCount(items) {
  let max = 0
  for (const item of items) {
    for (let i = 0; i < inKeyKeys.length; i++) {
      if (item[inKeyKeys[i]]) max = Math.max(max, i + 1)
    }
  }
  return max
}

async function loadFormula() {
  try {
    const body = await request(`/api/DefineFormula/getById?id=${encodeURIComponent(formulaId.value)}`)
    formula.value = body?.data ?? null
  } catch (e) {
    error.value = e.message
  }
}

async function load() {
  loading.value = true
  error.value = ''
  try {
    let url = `/api/DefineFormula/arg/list?formulaId=${encodeURIComponent(formulaId.value)}`
    if (queryTimeType.value) {
      url += `&timeType=${encodeURIComponent(queryTimeType.value)}`
    }
    const [body] = await Promise.all([request(url), loadMeasNameMap()])
    list.value = body?.data ?? []
    if (argCount.value === null) {
      argCount.value = inferArgCount(list.value)
    }
  } catch (e) {
    error.value = e.message
  } finally {
    loading.value = false
  }
}

async function loadOptions() {
  optionsLoading.value = true
  try {
    const timeType = encodeURIComponent(form.timeType)
    const [outBody, inBody] = await Promise.all([
      request(`/api/DefineMeas/measKyes?timeType=${timeType}&filter=true`),
      request(`/api/DefineMeas/measKyes?timeType=${timeType}&filter=false`),
    ])
    const outMap = { ...(outBody?.data ?? {}) }
    const inMap = inBody?.data ?? {}
    if (form.outKey && !(form.outKey in outMap)) {
      outMap[form.outKey] = inMap[form.outKey] ?? form.outKey
    }
    outKeyOptions.value = toSelectOptions(outMap)
    inKeyOptions.value = toSelectOptions(inMap)
  } catch (e) {
    error.value = e.message
  } finally {
    optionsLoading.value = false
  }
}

function openCreate() {
  const data = emptyForm()
  data.formulaId = Number(formulaId.value)
  Object.assign(form, data)
  editing.value = false
  error.value = ''
  showModal.value = true
  loadOptions()
}

function openEdit(item) {
  const data = emptyForm()
  data.id = item.id
  data.formulaId = item.formulaId ?? Number(formulaId.value)
  data.timeType = item.timeType ?? 'day'
  data.outKey = item.outKey ?? ''
  for (const key of inKeyKeys) {
    data[key] = item[key] ?? ''
  }
  Object.assign(form, data)
  editing.value = true
  error.value = ''
  showModal.value = true
  loadOptions()
}

function closeModal() {
  showModal.value = false
  editing.value = false
  error.value = ''
}

function buildFormPayload() {
  const count = argCount.value ?? 0
  const payload = {
    formulaId: Number(formulaId.value),
    timeType: form.timeType,
    outKey: form.outKey,
  }
  if (editing.value) payload.id = form.id
  inKeyKeys.forEach((key, i) => {
    payload[key] = i < count ? String(form[key] ?? '') : ''
  })
  return payload
}

async function save() {
  if (!String(form.outKey ?? '').trim()) {
    error.value = '输出 Key 不能为空'
    return
  }
  for (const idx of visibleInKeyIndices.value) {
    if (!String(form[`inKey${idx}`] ?? '').trim()) {
      error.value = `输入 Key ${idx} 不能为空`
      return
    }
  }
  saving.value = true
  error.value = ''
  try {
    if (editing.value) {
      await post('/api/DefineFormula/arg/updateById', buildFormPayload())
    } else {
      await post('/api/DefineFormula/arg/insert', buildFormPayload())
    }
    closeModal()
    await load()
  } catch (e) {
    error.value = e.message
  } finally {
    saving.value = false
  }
}

async function updateByIdAll(item) {
  if (!window.confirm(`确定将参数绑定 ${item.outKey} 修改为全部时间类型吗？`)) return
  error.value = ''
  try {
    await post('/api/DefineFormula/updateByIdAll', item)
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function deleteById(item) {
  if (!window.confirm(`确定删除参数绑定 ${item.outKey} 吗？`)) return
  error.value = ''
  try {
    await post('/api/DefineFormula/arg/deleteById', { id: item.id })
    await load()
  } catch (e) {
    error.value = e.message
  }
}

function backToList() {
  router.push({ name: 'formula-define' })
}

const showDebugModal = ref(false)
const debugItem = ref(null)
const debugForm = reactive({ timeType: 'day', time: '' })
const debugResult = ref('')
const debugValues = ref({})
const debugResults = ref({})
const debugError = ref('')
const debugRunning = ref(false)

const debugValueEntries = computed(() => Object.entries(debugValues.value))
const debugResultEntries = computed(() => Object.entries(debugResults.value))

function formatValue(value) {
  if (typeof value !== 'number') return String(value ?? '')
  if (Number.isInteger(value)) return String(value)
  return value.toFixed(4).replace(/0+$/, '').replace(/\.$/, '')
}

function pad2(n) {
  return String(n).padStart(2, '0')
}

function toInputTime(date) {
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())} ${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`
}

function defaultTime(timeType) {
  const start = new Date()
  if (timeType === 'year') start.setFullYear(start.getFullYear() - 1)
  else if (timeType === 'month') start.setMonth(start.getMonth() - 1)
  else if (timeType === 'day') start.setDate(start.getDate() - 1)
  else if (timeType === 'hour') start.setHours(start.getHours() - 1)
  else start.setHours(start.getHours() - 1)
  return toInputTime(start)
}

function openDebug(item) {
  debugItem.value = item
  debugForm.timeType = item.timeType ?? 'day'
  debugForm.time = defaultTime(debugForm.timeType)
  debugResult.value = ''
  debugValues.value = {}
  debugResults.value = {}
  debugError.value = ''
  showDebugModal.value = true
}

function closeDebug() {
  showDebugModal.value = false
  debugItem.value = null
  debugResult.value = ''
  debugValues.value = {}
  debugResults.value = {}
  debugError.value = ''
}

async function runDebug() {
  if (!debugItem.value) return
  if (!/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(debugForm.time)) {
    debugError.value = '时间格式应为 yyyy-MM-dd HH:mm:ss'
    debugResult.value = ''
    debugValues.value = {}
    debugResults.value = {}
    return
  }
  debugRunning.value = true
  debugError.value = ''
  debugResult.value = ''
  debugValues.value = {}
  debugResults.value = {}
  try {
    const body = await post('/api/DefineFormula/debug-run', {
      argId: debugItem.value.id,
      timeType: debugForm.timeType,
      time: debugForm.time,
    })
    debugResult.value = body?.data?.log ?? ''
    debugValues.value = body?.data?.valueCache ?? {}
    debugResults.value = body?.data?.resultCache ?? {}
  } catch (e) {
    debugError.value = e.message
  } finally {
    debugRunning.value = false
  }
}

onMounted(() => {
  loadFormula()
  load()
})
</script>

<template>
  <div class="card">
    <div class="toolbar">
      <button @click="backToList">返回公式定义</button>
      <h2 style="margin: 0; margin-right: auto">
        参数绑定
        <span class="muted">（公式 ID: {{ formulaId }}<template v-if="formulaDescription">，{{ formulaDescription }}</template>）</span>
      </h2>
      <button class="primary" :disabled="loading" @click="openCreate">新增参数绑定</button>
    </div>
    <div class="toolbar">
      <select v-model="queryTimeType">
        <option value="">全部时间尺度</option>
        <option v-for="type in timeTypes" :key="type" :value="type">{{ type }}</option>
      </select>
      <button class="primary" :disabled="loading" @click="load()">查询</button>
      <button :disabled="loading" @click="queryTimeType = ''; load()">重置</button>
    </div>

    <div v-if="error && !showModal" class="error">{{ error }}</div>

    <div class="table-wrap">
      <p v-if="loading" class="muted">加载中...</p>
      <table v-else>
        <thead>
          <tr>
            <th>时间尺度</th>
            <th>输出 Key</th>
            <th v-for="idx in visibleInKeyIndices" :key="idx">{{ argLabel(idx) }}</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="item in list" :key="item.id">
            <td>{{ item.timeType }}</td>
            <td :title="item.outKey">{{ measLabel(item.timeType, item.outKey) }}</td>
            <td v-for="idx in visibleInKeyIndices" :key="idx" :title="item[`inKey${idx}`]">
              {{ inKeyCellLabel(item, idx) }}
            </td>
            <td>
              <div class="row actions">
                <button @click="openEdit(item)">编辑</button>
                <button @click="updateByIdAll(item)">修改全部时间类型</button>
                <button @click="openDebug(item)">调试运行</button>
                <button @click="deleteById(item)">删除</button>
              </div>
            </td>
          </tr>
          <tr v-if="list.length === 0">
            <td :colspan="visibleInKeyIndices.length + 3" class="muted">暂无数据</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="showModal" class="modal-mask" @click.self="closeModal">
      <div class="modal">
        <div class="modal-header">
          <h3>{{ editing ? '编辑参数绑定' : '新增参数绑定' }}</h3>
          <button @click="closeModal">关闭</button>
        </div>
        <div class="form-rows">
          <div class="form-row">
            <span class="form-label">时间尺度 *</span>
            <select v-model="form.timeType" @change="loadOptions">
              <option v-for="type in timeTypes" :key="type" :value="type">{{ type }}</option>
            </select>
          </div>
          <div class="form-row">
            <span class="form-label">输出 Key *</span>
            <SearchSelect
              v-model="form.outKey"
              :options="outKeyOptions"
              :placeholder="optionsLoading ? '加载中...' : '请选择或输入筛选'"
            />
          </div>
          <div v-for="idx in visibleInKeyIndices" :key="idx" class="form-row">
            <span class="form-label">{{ argLabel(idx) }} *</span>
            <SearchSelect
              v-if="argType(idx) === 0"
              v-model="form[`inKey${idx}`]"
              :options="inKeyOptions"
              :placeholder="optionsLoading ? '加载中...' : '请选择或输入筛选'"
            />
            <input
              v-else-if="argType(idx) === 1"
              v-model="form[`inKey${idx}`]"
              class="in-key-input"
              type="text"
            />
            <input
              v-else
              v-model.number="form[`inKey${idx}`]"
              class="in-key-input"
              type="number"
            />
          </div>
        </div>
        <div v-if="error" class="error">{{ error }}</div>
        <div class="toolbar modal-actions">
          <button class="primary" :disabled="saving" @click="save">
            {{ saving ? '保存中...' : editing ? '保存修改' : '确认新增' }}
          </button>
          <button :disabled="saving" @click="closeModal">取消</button>
        </div>
      </div>
    </div>
    <div v-if="showDebugModal" class="modal-mask" @click.self="closeDebug">
      <div class="modal">
        <div class="modal-header">
          <h3>调试运行</h3>
          <button @click="closeDebug">关闭</button>
        </div>
        <div class="form-rows">
          <div class="form-row">
            <span class="form-label">时间尺度</span>
            <select v-model="debugForm.timeType">
              <option v-for="type in timeTypes" :key="type" :value="type">{{ type }}</option>
            </select>
          </div>
          <div class="form-row">
            <span class="form-label">时间 *</span>
            <DateTimePicker v-model="debugForm.time" />
          </div>
        </div>
        <div v-if="debugError" class="error">{{ debugError }}</div>
        <div v-if="debugResultEntries.length" class="debug-result">
          <div v-for="[id, ok] in debugResultEntries" :key="id">
            参数 #{{ id }}：{{ ok ? '运行成功' : '运行失败' }}
          </div>
        </div>
        <div v-if="debugValueEntries.length" class="debug-result">
          <div v-for="[key, value] in debugValueEntries" :key="key">
            {{ key }} = {{ formatValue(value) }}
          </div>
        </div>
        <div v-if="debugResult" class="debug-result">{{ debugResult }}</div>
        <div class="toolbar modal-actions">
          <button class="primary" :disabled="debugRunning" @click="runDebug">
            {{ debugRunning ? '运行中...' : '确定' }}
          </button>
          <button :disabled="debugRunning" @click="closeDebug">取消</button>
        </div>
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
  width: 620px;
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

.form-rows {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.form-row {
  display: flex;
  align-items: center;
  gap: 10px;
}

.form-label {
  flex: 0 0 90px;
  color: #374151;
  font-size: 13px;
}

.in-key-input {
  flex: 1;
  min-width: 0;
}

.modal-actions {
  margin-top: 16px;
  margin-bottom: 0;
}

.debug-result {
  margin-top: 12px;
  padding: 10px 12px;
  border-radius: 6px;
  background: #f3f4f6;
  color: #111827;
  font-size: 13px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  white-space: pre-wrap;
  word-break: break-word;
}
</style>
