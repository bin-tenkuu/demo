<script setup>
import {computed, onMounted, reactive, ref} from 'vue'
import {useRouter} from 'vue-router'
import DateTimePicker from '../components/DateTimePicker.vue'

const router = useRouter()
const argKeys = Array.from({ length: 10 }, (_, i) => `arg${i}`)
const typeKeys = Array.from({ length: 10 }, (_, i) => `type${i}`)
const typeOptions = [
  { value: 0, label: '0-measKey' },
  { value: 1, label: '1-string' },
  { value: 2, label: '2-number' },
]
const timeTypes = ['year', 'month', 'day', 'hour', 'min15']

const query = reactive({
  description: '',
  argCount: '',
})

const list = ref([])
const pageInfo = reactive({ current: 1, size: 10, pages: 0, total: 0 })
const loading = ref(false)
const saving = ref(false)
const error = ref('')

const editing = ref(false)
const showModal = ref(false)
const form = reactive(emptyForm())

const visibleArgIndices = computed(() => {
  const count = Number(form.argCount)
  if (!Number.isInteger(count) || count <= 0) return []
  return Array.from({ length: Math.min(count, 10) }, (_, i) => i)
})

function emptyForm() {
  const data = {
    id: null,
    description: '',
    luaScript: '',
    argCount: 0,
  }
  for (const key of argKeys) data[key] = ''
  for (const key of typeKeys) data[key] = 0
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

function buildQueryPayload() {
  const payload = {
    page: pageInfo.current,
    size: pageInfo.size,
  }
  if (query.description !== '') payload.description = query.description
  if (query.argCount !== '' && query.argCount !== null) payload.argCount = Number(query.argCount)
  return payload
}

async function load(page = pageInfo.current) {
  loading.value = true
  error.value = ''
  try {
    pageInfo.current = page
    const body = await post('/api/DefineFormula/page', buildQueryPayload())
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
  query.description = ''
  query.argCount = ''
  return search()
}

function openCreate() {
  Object.assign(form, emptyForm())
  editing.value = false
  error.value = ''
  showModal.value = true
}

function openEdit(item) {
  const data = emptyForm()
  data.id = item.id
  data.description = item.description ?? ''
  data.luaScript = item.luaScript ?? ''
  data.argCount = item.argCount ?? 0
  for (const key of argKeys) {
    data[key] = item[key] ?? ''
  }
  for (const key of typeKeys) {
    data[key] = item[key] ?? 0
  }
  Object.assign(form, data)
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
  const argCount = Number(form.argCount)
  const count = Number.isInteger(argCount) ? argCount : 0
  const payload = {
    description: form.description,
    luaScript: form.luaScript,
    argCount: count,
  }
  if (editing.value) payload.id = form.id
  argKeys.forEach((key, i) => {
    payload[key] = i < count ? (form[key] ?? '') : ''
    payload[typeKeys[i]] = i < count ? Number(form[typeKeys[i]] ?? 0) : null
  })
  return payload
}

async function save() {
  if (!form.description.trim()) {
    error.value = '公式描述不能为空'
    return
  }
  if (!form.luaScript.trim()) {
    error.value = '公式脚本不能为空'
    return
  }
  const count = Number(form.argCount)
  if (!Number.isInteger(count) || count < 0 || count > 10) {
    error.value = '参数数量必须为 0~10 的整数'
    return
  }
  saving.value = true
  error.value = ''
  try {
    if (editing.value) {
      await post('/api/DefineFormula/updateByIdAndType', buildFormPayload())
      closeModal()
      await load()
    } else {
      await post('/api/DefineFormula/insert', buildFormPayload())
      closeModal()
      await load(1)
    }
  } catch (e) {
    error.value = e.message
  } finally {
    saving.value = false
  }
}

async function deleteById(item) {
  if (!window.confirm(`确定删除公式 ${item.id} (${item.description}) 吗？`)) return
  error.value = ''
  try {
    await post('/api/DefineFormula/deleteById', { id: item.id })
    await load()
  } catch (e) {
    error.value = e.message
  }
}

function openArgs(item) {
  router.push({
    name: 'formula-args',
    params: { formulaId: item.id },
    query: {
      argCount: item.argCount ?? 0,
      description: item.description ?? '',
    },
  })
}

const showRunModal = ref(false)
const runForm = reactive({ timeType: 'day', time: '' })
const runLog = ref('')
const runValues = ref({})
const runError = ref('')
const running = ref(false)

const runEntries = computed(() => Object.entries(runValues.value))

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
  else start.setHours(start.getHours() - 1)
  return toInputTime(start)
}

function openRunAll() {
  runForm.timeType = 'day'
  runForm.time = defaultTime(runForm.timeType)
  runLog.value = ''
  runValues.value = {}
  runError.value = ''
  showRunModal.value = true
}

function closeRunAll() {
  showRunModal.value = false
  runLog.value = ''
  runValues.value = {}
  runError.value = ''
}

async function runAll() {
  if (!/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(runForm.time)) {
    runError.value = '时间格式应为 yyyy-MM-dd HH:mm:ss'
    runLog.value = ''
    return
  }
  running.value = true
  runError.value = ''
  runLog.value = ''
  runValues.value = {}
  try {
    const body = await post('/api/DefineFormula/run', {
      timeType: runForm.timeType,
      time: runForm.time,
    })
    runLog.value = body?.data?.log ?? ''
    runValues.value = body?.data?.valueCache ?? {}
  } catch (e) {
    runError.value = e.message
  } finally {
    running.value = false
  }
}

const showLuaModal = ref(false)
const luaScriptText = ref('')
const luaScriptError = ref('')
const luaScriptLoading = ref(false)

async function openLuaScript() {
  showLuaModal.value = true
  luaScriptLoading.value = true
  luaScriptError.value = ''
  luaScriptText.value = ''
  try {
    const res = await fetch('/api/DefineFormula/lua')
    if (!res.ok) {
      throw new Error(`请求失败 (${res.status})`)
    }
    luaScriptText.value = await res.text()
  } catch (e) {
    luaScriptError.value = e.message
  } finally {
    luaScriptLoading.value = false
  }
}

function closeLuaScript() {
  showLuaModal.value = false
  luaScriptText.value = ''
  luaScriptError.value = ''
}

function openGraph() {
  router.push({ name: 'formula-graph' })
}

onMounted(() => load(1))
</script>

<template>
  <div class="card">
    <div class="toolbar">
      <h2 style="margin: 0; margin-right: auto">公式定义</h2>
      <button @click="openGraph">参数绑定关系图</button>
      <button :disabled="loading" @click="openLuaScript">Lua脚本定义</button>
      <button :disabled="loading" @click="openRunAll">运行全部</button>
      <button class="primary" @click="openCreate">新增公式</button>
    </div>
    <div class="toolbar">
      <input v-model="query.description" placeholder="公式描述" />
      <input v-model="query.argCount" type="number" min="0" max="10" placeholder="参数数量" />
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
            <th>ID</th>
            <th>描述</th>
            <th>参数数量</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="item in list" :key="item.id">
            <td>{{ item.id }}</td>
            <td>{{ item.description }}</td>
            <td>{{ item.argCount }}</td>
            <td>
              <div class="row actions">
                <button @click="openEdit(item)">编辑</button>
                <button @click="openArgs(item)">参数绑定</button>
                <button @click="deleteById(item)">删除</button>
              </div>
            </td>
          </tr>
          <tr v-if="list.length === 0">
            <td colspan="4" class="muted">暂无数据</td>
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
          <h3>{{ editing ? '编辑公式' : '新增公式' }}</h3>
          <button @click="closeModal">关闭</button>
        </div>
        <div class="form-grid">
          <label>
            <span>公式 ID</span>
            <input :value="editing ? form.id : ''" placeholder="保存后自动生成" disabled />
          </label>
          <label>
            <span>描述 *</span>
            <input v-model="form.description" placeholder="公式描述" />
          </label>
          <label>
            <span>参数数量 *</span>
            <input v-model.number="form.argCount" type="number" min="0" max="10" />
          </label>
          <label class="full-row">
            <span>脚本 *</span>
            <textarea v-model="form.luaScript" rows="8" placeholder="Lua 脚本"></textarea>
          </label>
          <label v-for="idx in visibleArgIndices" :key="idx" class="full-row arg-row">
            <span>arg{{ idx }}</span>
            <select v-model.number="form[`type${idx}`]" class="arg-type-select">
              <option v-for="opt in typeOptions" :key="opt.value" :value="opt.value">
                {{ opt.label }}
              </option>
            </select>
            <input v-model="form[`arg${idx}`]" :placeholder="`arg${idx}`" />
          </label>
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
    <div v-if="showLuaModal" class="modal-mask" @click.self="closeLuaScript">
      <div class="modal">
        <div class="modal-header">
          <h3>Lua脚本定义</h3>
          <button @click="closeLuaScript">关闭</button>
        </div>
        <div v-if="luaScriptLoading" class="muted">加载中...</div>
        <div v-else-if="luaScriptError" class="error">{{ luaScriptError }}</div>
        <pre v-else class="run-log">{{ luaScriptText }}</pre>
      </div>
    </div>
    <div v-if="showRunModal" class="modal-mask" @click.self="closeRunAll">
      <div class="modal">
        <div class="modal-header">
          <h3>运行全部</h3>
          <button @click="closeRunAll">关闭</button>
        </div>
        <div class="form-grid">
          <label>
            <span>时间尺度</span>
            <select v-model="runForm.timeType">
              <option v-for="type in timeTypes" :key="type" :value="type">{{ type }}</option>
            </select>
          </label>
          <label>
            <span>时间 *</span>
            <DateTimePicker v-model="runForm.time" />
          </label>
        </div>
        <div v-if="runError" class="error">{{ runError }}</div>
        <div v-if="runEntries.length" class="run-result">
          <div class="run-result-title">计算结果</div>
          <div v-for="[key, value] in runEntries" :key="key" class="run-result-row">
            <span class="run-result-key">{{ key }}</span>
            <span class="run-result-value">{{ formatValue(value) }}</span>
          </div>
        </div>
        <div v-if="runLog" class="run-log">{{ runLog }}</div>
        <div class="toolbar modal-actions">
          <button class="primary" :disabled="running" @click="runAll">
            {{ running ? '运行中...' : '确定' }}
          </button>
          <button :disabled="running" @click="closeRunAll">取消</button>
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
  grid-template-columns: 1fr;
  gap: 12px;
}

.form-grid label {
  display: flex;
  align-items: center;
  gap: 10px;
  color: #374151;
  font-size: 13px;
}

.form-grid label > span {
  flex: 0 0 80px;
}

.form-grid label > input {
  flex: 1;
  min-width: 0;
}

.form-grid .full-row {
  grid-column: 1 / -1;
}

.form-grid textarea {
  flex: 1;
  min-width: 0;
  padding: 6px 10px;
  border-radius: 6px;
  border: 1px solid #d1d5db;
  font-size: 14px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  resize: vertical;
}

.modal-actions {
  margin-top: 16px;
  margin-bottom: 0;
}

.form-grid select {
  flex: 1;
  min-width: 0;
}

.form-grid .arg-type-select {
  flex: 0 0 110px;
}

.run-log {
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

.run-result {
  margin-top: 12px;
  border: 1px solid #e5e7eb;
  border-radius: 6px;
  overflow: hidden;
}

.run-result-title {
  padding: 6px 12px;
  background: #f9fafb;
  border-bottom: 1px solid #e5e7eb;
  color: #374151;
  font-size: 13px;
  font-weight: 600;
}

.run-result-row {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  padding: 4px 12px;
  font-size: 13px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

.run-result-row + .run-result-row {
  border-top: 1px solid #f3f4f6;
}

.run-result-key {
  color: #1f2937;
  word-break: break-all;
}

.run-result-value {
  color: #059669;
  font-weight: 600;
  white-space: nowrap;
}

</style>
