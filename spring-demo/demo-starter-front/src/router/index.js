import {createRouter, createWebHashHistory} from 'vue-router'

const routes = [
  { path: '/', name: 'index', component: () => import('../views/Index.vue') },
  { path: '/file', name: 'file', component: () => import('../views/File.vue') },
  {
    path: '/formula-define',
    name: 'formula-define',
    component: () => import('../views/FormulaDefine.vue'),
  },
  {
    path: '/formula-define/graph',
    name: 'formula-graph',
    component: () => import('../views/FormulaGraph.vue'),
  },
  {
    path: '/formula-define/:formulaId/args',
    name: 'formula-args',
    component: () => import('../views/FormulaArg.vue'),
  },
  { path: '/meas', name: 'meas', component: () => import('../views/DefineMeas.vue') },
]

export default createRouter({
  history: createWebHashHistory(),
  routes,
})
