<script setup>
import {computed, onMounted, reactive, ref} from 'vue'
import {useRoute, useRouter} from 'vue-router'
import SearchSelect from '../components/SearchSelect.vue'

const route = useRoute()
const router = useRouter()
const inKeyKeys = Array.from({ length: 10 }, (_, i) => `inKey${i}`)

const formulaId = computed(() => route.params.formulaId)
const formulaDescription = computed(() => route.query.description || '')

const argCount = ref(parseArgCount(route.query.argCount))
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

async function load() {
  loading.value = true
  error.value = ''
  try {
    const body = await request(
      `/api/DefineFormula/arg/list?formulaId=${encodeURIComponent(formulaId.value)}`,
    )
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
    const [outBody, inBody] = await Promise.all([
      request('/api/DefineMeas/measKyes?filter=true'),
      request('/api/DefineMeas/measKyes?filter=false'),
    ])
    outKeyOptions.value = (outBody?.data ?? []).map((item) => String(item))
    inKeyOptions.value = (inBody?.data ?? []).map((item) => String(item))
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
    outKey: form.outKey,
  }
  if (editing.value) payload.id = form.id
  inKeyKeys.forEach((key, i) => {
    payload[key] = i < count ? (form[key] ?? '') : ''
  })
  return payload
}

async function save() {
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

async function deleteById(item) {
  if (!window.confirm(`确定删除参数绑定 ${item.id} 吗？`)) return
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

onMounted(load)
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

    <div v-if="error && !showModal" class="error">{{ error }}</div>

    <div class="table-wrap">
      <p v-if="loading" class="muted">加载中...</p>
      <table v-else>
        <thead>
          <tr>
            <th>ID</th>
            <th>输出 Key</th>
            <th v-for="idx in visibleInKeyIndices" :key="idx">输入 Key {{ idx }}</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="item in list" :key="item.id">
            <td>{{ item.id }}</td>
            <td>{{ item.outKey }}</td>
            <td v-for="idx in visibleInKeyIndices" :key="idx">{{ item[`inKey${idx}`] }}</td>
            <td>
              <div class="row actions">
                <button @click="openEdit(item)">编辑</button>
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
            <span class="form-label">输出 Key</span>
            <SearchSelect
              v-model="form.outKey"
              :options="outKeyOptions"
              :placeholder="optionsLoading ? '加载中...' : '请选择或输入筛选'"
            />
          </div>
          <div v-for="idx in visibleInKeyIndices" :key="idx" class="form-row">
            <span class="form-label">输入 Key {{ idx }}</span>
            <SearchSelect
              v-model="form[`inKey${idx}`]"
              :options="inKeyOptions"
              :placeholder="optionsLoading ? '加载中...' : '请选择或输入筛选'"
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

.modal-actions {
  margin-top: 16px;
  margin-bottom: 0;
}
</style>
