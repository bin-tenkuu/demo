<script setup>
import {onMounted, ref} from 'vue'

const timeTypes = ['year', 'month', 'day', 'hour', 'min15']

const start = ref('')
const end = ref('')
const selectedTypes = ref([...timeTypes])
const includeTypes = ref(false)
const calcTime = ref([])
const loading = ref(false)
const error = ref('')

async function request(url) {
  loading.value = true
  error.value = ''
  try {
    const res = await fetch(url)
    if (!res.ok) throw new Error(`请求失败 (${res.status})`)
    const body = await res.json()
    calcTime.value = body.data ?? []
  } catch (e) {
    error.value = e.message
  } finally {
    loading.value = false
  }
}

function load() {
  return request('/FormulaTask/list')
}

async function startTask() {
  if (!start.value || !end.value) {
    error.value = '请填写开始和结束时间'
    return
  }
  const params = new URLSearchParams()
  params.append('start', start.value)
  params.append('end', end.value)
  for (const type of selectedTypes.value) {
    params.append('timeTypes', type)
  }
  await request(`/FormulaTask/start?${params.toString()}`)
}

function clear() {
  return request('/FormulaTask/clear')
}

onMounted(load)
</script>

<template>
  <div class="card">
    <h2>公式任务</h2>
    <div class="toolbar">
      <label class="row">
        开始
        <input v-model="start" type="datetime-local" :disabled="!includeTypes" />
      </label>
      <label class="row">
        结束
        <input v-model="end" type="datetime-local" :disabled="!includeTypes" />
      </label>
      <label class="row">
        <input v-model="includeTypes" type="checkbox" />
        按时间维度计算
      </label>
    </div>
    <div v-if="includeTypes" class="toolbar">
      <label v-for="type in timeTypes" :key="type" class="row">
        <input v-model="selectedTypes" type="checkbox" :value="type" />
        {{ type }}
      </label>
    </div>
    <div class="toolbar">
      <button
        class="primary"
        :disabled="loading || (includeTypes && selectedTypes.length === 0)"
        @click="startTask"
      >
        开始计算
      </button>
      <button :disabled="loading" @click="load">刷新当前计算</button>
      <button :disabled="loading" @click="clear">清空计算</button>
    </div>
    <p v-if="error" class="error">{{ error }}</p>
    <p v-if="loading" class="muted">加载中...</p>
    <table v-else>
      <thead>
        <tr>
          <th>当前计算时间</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="(item, idx) in calcTime" :key="idx">
          <td>{{ item }}</td>
        </tr>
        <tr v-if="calcTime.length === 0">
          <td class="muted">暂无任务</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
