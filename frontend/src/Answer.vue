<script setup lang="ts">
import { computed, ref } from 'vue'
import { BookOpen, Check, ChevronDown, Clock3, Copy, MessageSquareText, PenLine, SlidersHorizontal } from '@lucide/vue'
import { annotatedLines, type Reply } from './api'

const props = defineProps<{ answer: Reply }>()
defineEmits<{ edit: [] }>()
const labels = {
  answered: ['可回答', '复制回复'],
  partial: ['部分可答', '复制完整回复'],
  unknown: ['待核实', '复制核实话术'],
  clarify: ['需要澄清', '复制追问'],
}
const state = computed(() => labels[props.answer.status])
const lines = computed(() => annotatedLines(props.answer))
const selected = ref('')
const copied = ref<'idle' | 'success' | 'manual'>('idle')
const diagnostic = computed(() => props.answer.diagnostics)
const stopLabels: Record<string, string> = {
  not_needed: '无需补查',
  no_actionable_gap: '无补查线索',
  no_new_evidence: '未找到新依据',
  resolved: '补查完成',
  still_insufficient: '仍缺依据',
  error: '补查异常',
}

function time(ms?: number | null) {
  return ms == null ? '未上报' : ms + ' ms'
}

function viewSource(id: string) {
  selected.value = id
  const card = document.getElementById('source-' + id)
  card?.focus({ preventScroll: true })
  card?.scrollIntoView({ block: 'nearest' })
}

async function copy() {
  try {
    await navigator.clipboard.writeText(props.answer.copy_text)
    copied.value = 'success'
    window.setTimeout(() => copied.value = 'idle', 2000)
  } catch {
    copied.value = 'manual'
  }
}
</script>

<template>
  <div class="response">
    <article class="reply">
      <header><h2><MessageSquareText />建议回复</h2><span class="badge" :class="answer.status">{{ state[0] }}</span></header>
      <div class="body">
        <p v-for="(line, index) of lines" :key="index">{{ line.text }}<button
            v-for="ref in line.refs" :key="ref.id" class="citation" :class="{ selected: selected === ref.id }"
            :aria-label="'查看出处 ' + (answer.sources.indexOf(ref) + 1)" @click="viewSource(ref.id)">{{ answer.sources.indexOf(ref) + 1 }}</button></p>
      </div>
      <footer>
        <button v-if="answer.status === 'clarify'" class="text-button" @click="$emit('edit')"><PenLine />补充信息</button>
        <span v-else class="review-note">请核对后再发送</span>
        <button class="primary" aria-live="polite" @click="copy">
          <Check v-if="copied === 'success'" /><Copy v-else />
          {{ copied === 'success' ? '已复制' : state[1] }}
        </button>
      </footer>
      <label v-if="copied === 'manual'" class="manual">
        无法自动复制，请手动复制下面的话术
        <textarea :value="answer.copy_text" readonly rows="4" @focus="($event.target as HTMLTextAreaElement).select()"></textarea>
      </label>
    </article>

    <section class="sources">
      <h2><BookOpen />原文出处 <span>{{ answer.sources.length }}</span></h2>
      <p v-if="!answer.sources.length" class="empty">
        {{ answer.status === 'clarify' ? '补充问题后再查询适用的资料。' : '本次没有可引用的原文。' }}
      </p>
      <article v-for="(source, index) in answer.sources" :id="'source-' + source.id" :key="source.id"
        tabindex="-1" :class="{ selected: selected === source.id }">
        <h3><span class="citation">{{ index + 1 }}</span>{{ source.heading_path[0] }}</h3>
        <small>{{ source.heading_path.slice(1).join(' / ') }}</small>
        <blockquote>{{ source.original.replace(/\*\*([^*]+)\*\*/g, '$1') }}</blockquote>
        <small>{{ source.doc_id }} · {{ source.doc_version }} · 第 {{ source.line }} 行</small>
      </article>
    </section>

    <details class="diagnostics">
      <summary><SlidersHorizontal />查询详情 <span><Clock3 />{{ (diagnostic.elapsed_ms / 1000).toFixed(2) }} 秒</span><ChevronDown /></summary>
      <dl>
        <div><dt>方案</dt><dd>{{ diagnostic.variant }}{{ diagnostic.degraded ? ' · 已降级' : '' }}</dd></div>
        <div><dt>检索轮数</dt><dd>{{ diagnostic.retrieval_rounds }}</dd></div>
        <div><dt>生成调用</dt><dd>{{ diagnostic.generation_calls }} 次</dd></div>
        <div><dt>向量 Token</dt><dd>{{ diagnostic.embedding_tokens ?? '未上报' }}</dd></div>
        <div><dt>输入 Token</dt><dd>{{ diagnostic.input_tokens ?? '未上报' }}</dd></div>
        <div><dt>输出 Token</dt><dd>{{ diagnostic.output_tokens ?? '未上报' }}</dd></div>
        <div><dt>向量耗时</dt><dd>{{ time(diagnostic.embedding_ms) }}</dd></div>
        <div><dt>生成耗时</dt><dd>{{ time(diagnostic.generation_ms) }}</dd></div>
        <div v-if="diagnostic.supplement_stop">
          <dt>补查结果</dt>
          <dd>{{ stopLabels[diagnostic.supplement_stop] ?? '未上报' }}<template v-if="diagnostic.added_evidence"> · 新增 {{ diagnostic.added_evidence }} 行</template></dd>
        </div>
        <div class="full"><dt>知识版本</dt><dd>{{ answer.kb_version }}</dd></div>
        <div class="full"><dt>请求编号</dt><dd>{{ answer.request_id }}</dd></div>
      </dl>
    </details>
    <slot />
  </div>
</template>
