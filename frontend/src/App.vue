<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, shallowRef } from 'vue'
import {
  AlertCircle, ArrowRight, ArrowUpRight, BookOpen, CalendarDays, CircleHelp,
  History, Library, Lightbulb, LoaderCircle, LockKeyhole, Menu, MessageSquare, Mic,
  MonitorPlay, PanelLeft, PenLine, Plus, RefreshCw, Send, Trash2, Users, X,
} from '@lucide/vue'
import { ask, type Reply } from './api'
import Answer from './Answer.vue'
import book from './book.svg'

type HistoryItem = { question: string; answer: Reply }
const examples = [
  { label: '套餐与功能', icon: Users, color: 'blue', questions: [
    '基础版每个班最多能加多少名学生？', '专业版最多能让多少名学生同时开麦？', '机构版试用期有几天，周末也算吗？',
  ] },
  { label: '课程管理', icon: CalendarDays, color: 'violet', questions: [
    '误删的课节可以直接恢复吗？', '如何在网页管理端转交课程？', '排课提交后一直转圈，可以重新排课吗？',
  ] },
  { label: '回放与权限', icon: MonitorPlay, color: 'teal', questions: [
    '转交课程后，新老师能下载历史回放吗？', '在电脑上怎么看回放？能保存多久？', '主讲老师能下载已结束课节的回放吗？',
  ] },
  { label: '音视频排查', icon: Mic, color: 'orange', questions: [
    'Mac 上麦克风是灰色的，怎么处理？', '能听到测试音，听不到老师怎么办？', '同一教室里有回声，怎么处理？',
  ] },
]
const batch = ref(0)
const recent = shallowRef<HistoryItem[]>([])
const selected = shallowRef<HistoryItem>()
const question = ref('')
const submitted = ref('')
const loading = ref(false)
const error = ref('')
const ready = ref<boolean>()
const collapsed = ref(false)
const menuOpen = ref(false)
const dialog = ref<HTMLDialogElement>()
const editor = ref<HTMLTextAreaElement>()
const main = ref<HTMLElement>()
const submittedView = computed(() => !!submitted.value)
const shortcut = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘ K' : 'Ctrl K'
const limit = ref(1000)
const length = computed(() => Array.from(question.value).length)
const invalid = computed(() => !question.value.trim() || length.value > limit.value)
let active: AbortController | undefined
let probe: AbortController | undefined

async function checkService() {
  probe?.abort()
  const request = probe = new AbortController()
  ready.value = undefined
  try {
    const res = await fetch('/readyz', { signal: AbortSignal.any([request.signal, AbortSignal.timeout(5000)]) })
    const data = await res.json()
    if (probe !== request) return
    const max = data.question_limit
    limit.value = Number.isInteger(max) && max > 0 && max <= 1000 ? max : 1000
    ready.value = res.ok && data.status === 'ready'
  } catch {
    if (probe === request) ready.value = false
  }
}

function clearView() {
  active?.abort()
  active = undefined
  loading.value = false
  submitted.value = ''
  menuOpen.value = false
  selected.value = undefined
  error.value = ''
  if (main.value) main.value.scrollTop = 0
}

function compose(text = '') {
  clearView()
  question.value = text
  nextTick(() => {
    editor.value?.focus()
    editor.value?.setSelectionRange(text.length, text.length)
  })
}

function revisit(item: HistoryItem) {
  clearView()
  selected.value = item
  submitted.value = item.question
}

function clearHistory() {
  recent.value = []
  if (selected.value) compose()
}

async function submit(text: string) {
  const query = text.trim()
  if (!query || Array.from(text).length > limit.value || loading.value) return
  clearView()
  question.value = ''
  submitted.value = query
  loading.value = true
  const request = active = new AbortController()
  const deadline = AbortSignal.timeout(35000)
  try {
    const answer = await ask(query, AbortSignal.any([request.signal, deadline]))
    if (active !== request) return
    ready.value = true
    const item = { question: query, answer }
    selected.value = item
    const previous = recent.value.filter(entry =>
      entry.answer.kb_version === answer.kb_version && entry.question !== query)
    recent.value = [item, ...previous].slice(0, 15)
  } catch (cause) {
    if (active !== request) return
    error.value = deadline.aborted ? '查询超时，请重试。'
      : cause instanceof TypeError || cause instanceof SyntaxError
        ? '连接失败，请检查网络和服务状态。' : (cause as Error).message
    void checkService()
  } finally {
    if (active === request) loading.value = false
  }
}

function handleEnter(event: KeyboardEvent) {
  if (event.shiftKey || event.isComposing || event.keyCode === 229) return
  event.preventDefault()
  void submit(question.value)
}

function shortcutKey(event: KeyboardEvent) {
  if (event.isComposing || dialog.value?.open) return
  if (event.key === 'Escape') menuOpen.value = false
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault()
    compose()
  }
}

onMounted(() => {
  void checkService()
  window.addEventListener('keydown', shortcutKey)
})
onUnmounted(() => {
  active?.abort()
  probe?.abort()
  window.removeEventListener('keydown', shortcutKey)
})
</script>

<template>
  <div class="workspace" :class="{ collapsed, 'menu-open': menuOpen }">
    <button v-if="menuOpen" class="veil" aria-label="关闭侧栏" @click="menuOpen = false"></button>
    <aside class="sidebar" aria-label="提问记录">
      <div class="brand">
        <img src="/mark.svg" width="34" height="34" alt="" />
        <strong>EduDesk</strong>
        <button class="icon mobile" aria-label="关闭菜单" @click="menuOpen = false"><X /></button>
      </div>
      <button class="new" @click="compose()"><Plus />新提问 <kbd>{{ shortcut }}</kbd></button>
      <div class="recent-label">
        <History /> 最近提问
        <button v-if="recent.length" class="icon" title="清空本页提问记录" aria-label="清空提问记录" @click="clearHistory"><Trash2 /></button>
      </div>
      <nav>
        <p v-if="!recent.length" class="empty">暂无提问记录</p>
        <button v-for="entry in recent" :key="entry.answer.request_id"
          class="entry" :class="{ active: selected === entry }"
          :title="entry.question" @click="revisit(entry)">
          <MessageSquare /><span>{{ entry.question }}</span>
        </button>
      </nav>
      <footer class="library">
        <span class="library-icon"><Library /></span>
        <div><strong>云课台知识库</strong>
          <span class="health" :class="{ offline: ready === false, pending: ready === undefined }">
            <i></i>{{ ready === undefined ? '正在连接' : ready ? '服务就绪' : '暂未就绪' }}
          </span>
        </div>
        <button v-if="ready === false" class="icon" aria-label="检查连接" @click="checkService"><RefreshCw /></button>
      </footer>
    </aside>

    <main ref="main">
      <header class="top">
        <button class="icon desktop" :aria-label="collapsed ? '展开侧栏' : '收起侧栏'" @click="collapsed = !collapsed"><PanelLeft /></button>
        <button class="icon mobile" aria-label="打开菜单" @click="menuOpen = true"><Menu /></button>
        <span class="separator"></span>
        <strong>客服工作台</strong>
        <button class="text-button help" @click="dialog?.showModal()"><CircleHelp />使用指南</button>
      </header>

      <section v-if="!submittedView" class="landing">
        <img class="hero" alt="" :src="book" />
        <h1>云课台知识助手</h1>
        <p class="subtitle">输入客户问题，获取带有原文出处的回复建议</p>
        <form class="composer" @submit.prevent="submit(question)">
          <textarea ref="editor" v-model="question" aria-label="客户问题" rows="3"
            placeholder="粘贴或输入客户的问题…" @keydown.enter="handleEnter"></textarea>
          <div class="actions">
            <span v-if="length" class="hint" :class="{ over: length > limit }">{{ length }} / {{ limit }}
              <button class="icon" type="button" title="清空" aria-label="清空输入" @click="compose()"><X /></button>
            </span>
            <span v-else class="hint"><LockKeyhole />模拟资料，请勿输入真实客户信息</span>
            <span class="keys">Shift + Enter 换行</span>
            <button type="submit" class="primary submit" :disabled="invalid">查询答案 <Send /></button>
          </div>
        </form>
        <div class="suggestions">
          <div class="suggestions-heading">
            <h2><Lightbulb />试试这些问题</h2>
            <button class="text-button" @click="batch = (batch + 1) % 3"><RefreshCw />换一批</button>
          </div>
          <div class="cards">
            <button v-for="item in examples" :key="item.label" class="sample"
              @click="submit(item.questions[batch])">
              <span :class="['tile', item.color]"><component :is="item.icon" /></span>
              <span><strong>{{ item.label }}</strong>{{ item.questions[batch] }}</span>
              <ArrowUpRight class="go" />
            </button>
          </div>
        </div>
      </section>

      <section v-else class="results">
        <div class="query-heading">
          <h2><MessageSquare />客户问题</h2>
          <button class="text-button" @click="compose(submitted)"><PenLine />修改问题</button>
          <button class="soft-button" @click="compose()"><Plus />新提问</button>
        </div>
        <h1>{{ submitted }}</h1>
        <div v-if="loading" class="notice" role="status">
          <LoaderCircle class="spin" /> 正在查询知识库并核对原文…
          <button class="text-button" @click="compose(submitted)">取消</button>
        </div>
        <div v-else-if="error" class="notice" role="alert">
          <AlertCircle />{{ error }}<button class="soft-button" @click="submit(submitted)"><RefreshCw />重试</button>
        </div>
        <Answer v-else-if="selected" :key="selected.answer.request_id" :answer="selected.answer"
          @edit="compose(submitted)" />
      </section>
    </main>

    <dialog ref="dialog" aria-labelledby="guide">
      <div class="guide-heading">
        <h2 id="guide"><BookOpen />使用指南</h2>
        <button class="icon" aria-label="关闭指南" @click="dialog?.close()"><X /></button>
      </div>
      <p>这里使用云课台的模拟手册，仅供体验。提问会发送至阿里云百炼处理，请使用模拟问题，不要输入姓名、电话、账号等真实客户信息。</p>
      <h3>提问</h3>
      <p>描述角色、套餐、设备或操作步骤，按 Enter 查询。Shift + Enter 换行，{{ shortcut }} 开始新提问。点击示例会直接查询。</p>
      <h3>核对与复制</h3>
      <p>点击回复旁的数字查看对应原文。确认条件和例外后再复制。复制时会保留未知项，去掉出处编号和内部提示。</p>
      <h3>补充问题</h3>
      <p>每次查询相互独立。请用“修改问题”补充条件。助手无法查询实际账号和订单。最近 15 条成功查询只在本页保留，刷新后清空。</p>
      <button class="primary" @click="dialog?.close()">开始使用 <ArrowRight /></button>
    </dialog>
  </div>
</template>
