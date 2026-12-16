<script setup>
import {RouterLink, RouterView} from 'vue-router'
</script>

<template>
  <div class="layout">
    <header class="header">
      <span class="brand">demo-starter-front</span>
      <nav class="nav">
        <RouterLink to="/">首页</RouterLink>
        <RouterLink to="/file">文件</RouterLink>
        <RouterLink to="/formula">公式</RouterLink>
        <RouterLink to="/formula-define">公式定义</RouterLink>
        <RouterLink to="/meas">测点定义</RouterLink>
      </nav>
    </header>
    <main class="main">
      <RouterView />
    </main>
  </div>
</template>
