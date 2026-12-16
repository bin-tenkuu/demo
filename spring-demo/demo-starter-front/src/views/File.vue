<script setup>
import {onMounted, ref} from 'vue'

const path = ref('/')
const files = ref([])
const loading = ref(false)
const uploading = ref(false)
const error = ref('')
const selectedFile = ref(null)

function joinPath(base, name) {
  return `${base.replace(/\/+$/, '')}/${name}`
}

async function load() {
  loading.value = true
  error.value = ''
  try {
    const res = await fetch(`/file/list?path=${encodeURIComponent(path.value)}`)
    if (!res.ok) throw new Error(`加载失败 (${res.status})`)
    files.value = await res.json()
  } catch (e) {
    error.value = e.message
  } finally {
    loading.value = false
  }
}

function enter(item) {
  path.value = joinPath(path.value, item.name)
  load()
}

function back() {
  if (path.value === '/' || path.value === '') return
  const parts = path.value.replace(/\/+$/, '').split('/')
  parts.pop()
  path.value = parts.join('/') || '/'
  load()
}

async function upload() {
  if (!selectedFile.value) return
  uploading.value = true
  error.value = ''
  try {
    const form = new FormData()
    form.append('path', path.value)
    form.append('file', selectedFile.value)
    const res = await fetch('/file/upload', { method: 'POST', body: form })
    if (!res.ok) throw new Error(`上传失败 (${res.status})`)
    selectedFile.value = null
    await load()
  } catch (e) {
    error.value = e.message
  } finally {
    uploading.value = false
  }
}

function onFileChange(e) {
  selectedFile.value = e.target.files[0] || null
}

function downloadUrl(item) {
  return `/file/download?path=${encodeURIComponent(joinPath(path.value, item.name))}`
}

onMounted(load)
</script>

<template>
  <div class="card">
    <h2>文件管理</h2>
    <div class="toolbar">
      <button :disabled="path === '/'" @click="back">返回上级</button>
      <span class="muted">当前路径：{{ path }}</span>
      <button @click="load">刷新</button>
      <input type="file" @change="onFileChange" />
      <button class="primary" :disabled="!selectedFile || uploading" @click="upload">
        {{ uploading ? '上传中...' : '上传' }}
      </button>
    </div>
    <p v-if="error" class="error">{{ error }}</p>
    <p v-if="loading" class="muted">加载中...</p>
    <table v-else>
      <thead>
        <tr>
          <th>名称</th>
          <th>大小</th>
          <th>操作</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="item in files" :key="item.name">
          <td>
            <a v-if="item.dir" href="#" @click.prevent="enter(item)">{{ item.name }}/</a>
            <template v-else>{{ item.name }}</template>
          </td>
          <td>{{ item.dir ? '-' : item.size }}</td>
          <td>
            <a v-if="!item.dir" :href="downloadUrl(item)">下载</a>
          </td>
        </tr>
        <tr v-if="files.length === 0">
          <td colspan="3" class="muted">空目录</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
