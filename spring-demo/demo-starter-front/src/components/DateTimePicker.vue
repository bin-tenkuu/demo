<script setup>
import {computed, onBeforeUnmount, onMounted, ref, watch} from 'vue'

const props = defineProps({
  modelValue: { type: String, default: '' },
  placeholder: { type: String, default: 'yyyy-MM-dd HH:mm:ss' },
})

const emit = defineEmits(['update:modelValue'])

const root = ref(null)
const open = ref(false)

const now = new Date()
const year = ref(now.getFullYear())
const month = ref(now.getMonth() + 1)
const day = ref(now.getDate())
const hour = ref(now.getHours())
const minute = ref(now.getMinutes())

const years = Array.from({ length: 101 }, (_, i) => 1970 + i)
const months = Array.from({ length: 12 }, (_, i) => i + 1)
const hours = Array.from({ length: 24 }, (_, i) => i)
const minutes = Array.from({ length: 60 }, (_, i) => i)

const daysInMonth = computed(() => new Date(year.value, month.value, 0).getDate())
const days = computed(() => Array.from({ length: daysInMonth.value }, (_, i) => i + 1))

const display = computed(() => props.modelValue || '')

function pad2(n) {
  return String(n).padStart(2, '0')
}

function parse(value) {
  const match = /^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})(?::(\d{2}))?$/.exec(value || '')
  if (!match) return null
  return {
    year: Number(match[1]),
    month: Number(match[2]),
    day: Number(match[3]),
    hour: Number(match[4]),
    minute: Number(match[5]),
  }
}

function syncFromModel(value) {
  const parsed = parse(value)
  if (!parsed) return
  year.value = parsed.year
  month.value = parsed.month
  day.value = parsed.day
  hour.value = parsed.hour
  minute.value = parsed.minute
}

watch(
  () => props.modelValue,
  (value) => syncFromModel(value),
  { immediate: true },
)

function emitValue() {
  if (day.value > daysInMonth.value) day.value = daysInMonth.value
  emit(
    'update:modelValue',
    `${year.value}-${pad2(month.value)}-${pad2(day.value)} ${pad2(hour.value)}:${pad2(minute.value)}:00`,
  )
}

function openPicker() {
  open.value = true
}

function close() {
  open.value = false
}

function onDocumentMouseDown(event) {
  if (root.value && !root.value.contains(event.target)) close()
}

onMounted(() => document.addEventListener('mousedown', onDocumentMouseDown))
onBeforeUnmount(() => document.removeEventListener('mousedown', onDocumentMouseDown))
</script>

<template>
  <div ref="root" class="date-time-picker">
    <input
      :value="display"
      :placeholder="placeholder"
      readonly
      @focus="openPicker"
      @click="openPicker"
    />
    <div v-if="open" class="picker-panel">
      <select v-model.number="year" @change="emitValue">
        <option v-for="y in years" :key="y" :value="y">{{ y }}年</option>
      </select>
      <select v-model.number="month" @change="emitValue">
        <option v-for="m in months" :key="m" :value="m">{{ pad2(m) }}月</option>
      </select>
      <select v-model.number="day" @change="emitValue">
        <option v-for="d in days" :key="d" :value="d">{{ pad2(d) }}日</option>
      </select>
      <select v-model.number="hour" @change="emitValue">
        <option v-for="h in hours" :key="h" :value="h">{{ pad2(h) }}时</option>
      </select>
      <select v-model.number="minute" @change="emitValue">
        <option v-for="mi in minutes" :key="mi" :value="mi">{{ pad2(mi) }}分</option>
      </select>
    </div>
  </div>
</template>

<style scoped>
.date-time-picker {
  position: relative;
  display: inline-flex;
  flex: 1;
}

.date-time-picker input {
  width: 100%;
  cursor: pointer;
}

.picker-panel {
  position: absolute;
  top: calc(100% + 4px);
  left: 0;
  z-index: 100;
  display: flex;
  gap: 4px;
  padding: 8px;
  background: #fff;
  border: 1px solid #d0d7de;
  border-radius: 6px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
}

.picker-panel select {
  padding: 4px;
}
</style>
