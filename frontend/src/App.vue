<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, shallowRef } from 'vue'
import {
  AlertCircle, ArrowRight, ArrowUpRight, BookOpen, ChevronRight, CircleHelp,
  History, Library, Lightbulb, LoaderCircle, LockKeyhole, Menu, MessageSquare,
  PanelLeft, PenLine, Plus, RefreshCw, Send, Trash2, X,
} from '@lucide/vue'
import { ask, type Reply } from './api'
import { featured, groups, type Scenario } from './examples'
import Answer from './Answer.vue'
import book from './book.svg'

// 只在本页保存精选入口，手动输入同一句话也按普通提问处理。
type Query = { question: string; scenario?: Scenario }
type HistoryItem = Query & { answer: Reply }
const recent = shallowRef<HistoryItem[]>([])
const selected = shallowRef<HistoryItem>()
const question = ref('')
const submitted = shallowRef<Query>()
const loading = ref(false)
const error = ref('')
const ready = ref<boolean>()
const collapsed = ref(false)
const menuOpen = ref(false)
const dialog = ref<HTMLDialogElement>()
const more = ref<HTMLDialogElement>()
const editor = ref<HTMLTextAreaElement>()
const queryHeading = ref<HTMLHeadingElement>()
const main = ref<HTMLElement>()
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
  submitted.value = undefined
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

function showQuery(query: Query) {
  clearView()
  submitted.value = query
  nextTick(() => queryHeading.value?.focus({ preventScroll: true }))
}

function revisit(item: HistoryItem) {
  showQuery(item)
  selected.value = item
}

function clearHistory() {
  recent.value = []
  if (selected.value) compose()
}

async function submit(text: string, scenario?: Scenario) {
  const query = text.trim()
  if (!query || Array.from(text).length > limit.value || loading.value) return
  if (more.value?.open) more.value.close()
  question.value = ''
  const prompt = { question: query, scenario }
  showQuery(prompt)
  loading.value = true
  const request = active = new AbortController()
  const deadline = AbortSignal.timeout(35000)
  try {
    const answer = await ask(query, AbortSignal.any([request.signal, deadline]))
    if (active !== request) return
    ready.value = true
    const item = { ...prompt, answer }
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
  if (event.isComposing || dialog.value?.open || more.value?.open) return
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

      <section v-if="!submitted" class="landing">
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
        <section class="suggestions" aria-labelledby="featured-heading">
          <div class="suggestions-heading">
            <h2 id="featured-heading"><Lightbulb />精选问答体验</h2>
            <p>点击卡片直接提问，查看回复和原文依据</p>
            <button class="text-button" aria-haspopup="dialog" @click="more?.showModal()">更多示例<ChevronRight /></button>
          </div>
          <div class="cards">
            <button v-for="item in featured" :key="item.id" class="example"
              @click="submit(item.question, item.id)">
              <span :class="['tile', item.color]"><component :is="item.icon" /></span>
              <strong>{{ item.label }}</strong>
              <ArrowUpRight class="go" aria-hidden="true" />
              <span class="example-question">
                <span v-for="(phrase, index) in item.question.split(/(?<=[，。])/)" :key="index">{{ phrase }}</span>
              </span>
            </button>
          </div>
        </section>
      </section>

      <section v-else class="results">
        <div class="query-heading">
          <h2><MessageSquare />客户问题</h2>
          <button class="text-button" @click="compose(submitted.question)"><PenLine />修改问题</button>
          <button class="soft-button" @click="compose()"><Plus />新提问</button>
        </div>
        <h1 ref="queryHeading" tabindex="-1">{{ submitted.question }}</h1>
        <div v-if="loading" class="notice" role="status">
          <LoaderCircle class="spin" /> 正在查询知识库并核对原文…
          <button class="text-button" @click="compose(submitted.question)">取消</button>
        </div>
        <div v-else-if="error" class="notice" role="alert">
          <AlertCircle />{{ error }}<button class="soft-button" @click="submit(submitted.question, submitted.scenario)"><RefreshCw />重试</button>
        </div>
        <Answer v-else-if="selected" :key="selected.answer.request_id" :answer="selected.answer"
          @edit="compose(submitted.question)">
          <nav v-if="selected?.scenario" class="scenarios" aria-label="继续体验其他问答场景">
            <span>继续体验其他问答场景</span>
            <button v-for="item in featured" :key="item.id" :title="item.question"
              :disabled="item.id === selected.scenario" :aria-current="item.id === selected.scenario"
              @click="submit(item.question, item.id)">
              <component :is="item.icon" />{{ item.label }}
            </button>
          </nav>
        </Answer>
      </section>
    </main>

    <dialog ref="more" class="more-examples" aria-labelledby="more-heading" @click.self="more?.close()">
      <div class="more-content">
        <div class="guide-heading">
          <h2 id="more-heading">更多示例</h2>
          <button class="icon" aria-label="关闭更多示例" @click="more?.close()"><X /></button>
        </div>
        <p>选择一个问题，直接查询知识库</p>
        <div class="example-groups">
          <section v-for="group in groups" :key="group.label" class="example-group">
            <h3><span :class="['tile', group.color]"><component :is="group.icon" /></span>{{ group.label }}</h3>
            <button v-for="text in group.questions" :key="text" @click="submit(text)">
              {{ text }}<ArrowUpRight class="go" aria-hidden="true" />
            </button>
          </section>
        </div>
      </div>
    </dialog>

    <dialog ref="dialog" aria-labelledby="guide">
      <div class="guide-heading">
        <h2 id="guide"><BookOpen />使用指南</h2>
        <button class="icon" aria-label="关闭指南" @click="dialog?.close()"><X /></button>
      </div>
      <p>这里使用云课台的模拟手册，仅供体验。提问会发送至阿里云百炼处理，请使用模拟问题，不要输入姓名、电话、账号等真实客户信息。</p>
      <h3>提问</h3>
      <p>描述角色、套餐、设备或操作步骤，按 Enter 查询。Shift + Enter 换行，{{ shortcut }} 开始新提问。点击精选卡片直接提问，在回复下方可切换场景。「更多示例」按业务分类列出其他问题。</p>
      <h3>核对与复制</h3>
      <p>点击回复旁的数字查看对应原文。确认条件和例外后再复制。复制时会保留未知项，去掉出处编号和内部提示。</p>
      <h3>补充问题</h3>
      <p>每次查询相互独立。请用“修改问题”补充条件。助手无法查询实际账号和订单。最近 15 条成功查询只在本页保留，刷新后清空。</p>
      <button class="primary" @click="dialog?.close()">开始使用 <ArrowRight /></button>
    </dialog>
  </div>
</template>
