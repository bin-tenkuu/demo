<script setup>
import {computed, reactive, ref, watch} from 'vue'
import DateTimePicker from './DateTimePicker.vue'

const props = defineProps({
  visible: { type: Boolean, default: false },
  initialTimeType: { type: String, default: 'day' },
  skipFormulaIds: { type: Array, default: () => [] },
})

const emit = defineEmits(['close', 'done'])

const timeTypes = ['year', 'month', 'day', 'hour', 'min15']
const runForm = reactive({ timeType: 'day', time: '', saveData: false })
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

function reset() {
  runForm.timeType = props.initialTimeType
  runForm.time = defaultTime(runForm.timeType)
  runForm.saveData = false
  runLog.value = ''
  runValues.value = {}
  runError.value = ''
  running.value = false
}

watch(() => props.visible, (value) => {
  if (value) reset()
}, { immediate: true })

function closeRunAll() {
  emit('close')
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
    const payload = {
      timeType: runForm.timeType,
      time: runForm.time,
      saveData: runForm.saveData,
    }
    if (props.skipFormulaIds?.length) payload.skipFormulaIds = props.skipFormulaIds
    const res = await fetch('/api/DefineFormula/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
    const text = await res.text()
    let body = null
    if (text) {
      try {
        body = JSON.parse(text)
      } catch {
        body = null
      }
    }
    if (!res.ok) {
      throw new Error(body?.message || body?.error || `请求失败 (${res.status})`)
    }
    if (body && body.code !== undefined && body.code !== 200) {
      throw new Error(body.message || '请求失败')
    }
    runLog.value = body?.data?.log ?? ''
    runValues.value = body?.data?.valueCache ?? {}
    emit('done', body?.data)
  } catch (e) {
    runError.value = e.message
  } finally {
    running.value = false
  }
}
</script>

<template>
  <div v-if="visible" class="modal-mask" @click.self="closeRunAll">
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
      <div class="save-data-row">
        <label>
          <input v-model="runForm.saveData" type="checkbox" />
          保存数据
        </label>
        <span class="muted">勾选后运行将把计算结果写入数据库</span>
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
</template>

<style scoped>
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

.form-grid select {
  flex: 1;
  min-width: 0;
}

.modal-actions {
  margin-top: 16px;
  margin-bottom: 0;
}

.save-data-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 12px;
  color: #374151;
  font-size: 13px;
}

.save-data-row label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.save-data-row input {
  padding: 0;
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
