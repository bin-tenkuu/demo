<script setup>
import {computed, onBeforeUnmount, onMounted, ref, watch} from 'vue'

const props = defineProps({
  modelValue: { type: String, default: '' },
  options: { type: Array, default: () => [] },
  placeholder: { type: String, default: '' },
})

const emit = defineEmits(['update:modelValue'])

const root = ref(null)
const input = ref(null)
const open = ref(false)
const filtering = ref(false)

const normalizedOptions = computed(() =>
  (props.options ?? []).map((item) => {
    if (item !== null && typeof item === 'object') {
      const value = String(item.value ?? '')
      const label = String(item.label ?? value)
      return { value, label }
    }
    const value = String(item)
    return { value, label: value }
  }),
)

function labelOf(value) {
  const str = value ?? ''
  const matched = normalizedOptions.value.find((item) => item.value === String(str))
  return matched ? matched.label : str
}

const text = ref(labelOf(props.modelValue))

const filteredOptions = computed(() => {
  const list = normalizedOptions.value
  if (!filtering.value) return list
  const keyword = text.value.trim().toLowerCase()
  if (!keyword) return list
  return list.filter(
    (item) =>
      item.label.toLowerCase().includes(keyword) || item.value.toLowerCase().includes(keyword),
  )
})

watch(
  () => props.modelValue,
  (value) => {
    if (!filtering.value) text.value = value ? labelOf(value) : ''
  },
)

watch(normalizedOptions, () => {
  if (!filtering.value) text.value = props.modelValue ? labelOf(props.modelValue) : ''
})

function onFocus() {
  open.value = true
  filtering.value = false
  if (input.value) input.value.select()
}

function onInput(event) {
  text.value = event.target.value
  filtering.value = true
  open.value = true
}

function selectOption(option) {
  text.value = option.label
  filtering.value = false
  open.value = false
  emit('update:modelValue', option.value)
}

function close() {
  open.value = false
  filtering.value = false
  text.value = props.modelValue ? labelOf(props.modelValue) : ''
}

function onDocumentMouseDown(event) {
  if (root.value && !root.value.contains(event.target)) close()
}

onMounted(() => document.addEventListener('mousedown', onDocumentMouseDown))
onBeforeUnmount(() => document.removeEventListener('mousedown', onDocumentMouseDown))
</script>

<template>
  <div ref="root" class="search-select">
    <input
      ref="input"
      :value="text"
      :placeholder="placeholder"
      @focus="onFocus"
      @input="onInput"
      @blur="close"
    />
    <ul v-if="open" class="options">
      <li
        v-for="option in filteredOptions"
        :key="option.value"
        :class="{ selected: option.value === modelValue }"
        :title="option.value"
        @mousedown.prevent="selectOption(option)"
      >
        {{ option.label }}
      </li>
      <li v-if="filteredOptions.length === 0" class="empty">无匹配项</li>
    </ul>
  </div>
</template>

<style scoped>
.search-select {
  position: relative;
  flex: 1;
  min-width: 0;
}

.search-select input {
  width: 100%;
}

.options {
  position: absolute;
  top: calc(100% + 4px);
  left: 0;
  right: 0;
  margin: 0;
  padding: 4px 0;
  list-style: none;
  background: #fff;
  border: 1px solid #d1d5db;
  border-radius: 6px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
  max-height: 200px;
  overflow-y: auto;
  z-index: 10;
}

.options li {
  padding: 6px 10px;
  font-size: 14px;
  color: #213547;
  cursor: pointer;
}

.options li:hover {
  background: #f3f4f6;
}

.options li.selected {
  background: #eef2ff;
  color: #4f46e5;
}

.options li.empty {
  color: #9ca3af;
  cursor: default;
  background: none;
}
</style>
