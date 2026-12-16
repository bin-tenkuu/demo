<script setup>
import {RouterLink} from 'vue-router'
</script>

<template>
  <div>
    <div class="card">
      <h2>欢迎</h2>
      <p class="muted">demo-starter 前端演示，选择下方的功能页面。</p>
    </div>
    <div class="grid">
      <RouterLink class="link-card" to="/file">
        <h3>文件管理</h3>
        <p>浏览、上传和下载后端文件。</p>
      </RouterLink>
      <RouterLink class="link-card" to="/formula">
        <h3>公式任务</h3>
        <p>启动、查看和清空公式计算任务。</p>
      </RouterLink>
      <RouterLink class="link-card" to="/formula-define">
        <h3>公式定义</h3>
        <p>管理公式定义及参数绑定。</p>
      </RouterLink>
      <RouterLink class="link-card" to="/meas">
        <h3>测点定义</h3>
        <p>查询、新增、修改和删除测点定义。</p>
      </RouterLink>
    </div>
  </div>
</template>
