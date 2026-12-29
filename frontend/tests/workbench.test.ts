// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createApp, nextTick, type App as VueApp } from 'vue'
import App from '../src/App.vue'
import type { Reply, Status } from '../src/api'

const writeText = vi.fn()
const query = vi.fn<typeof fetch>()
let app: VueApp
function get<T extends HTMLElement = HTMLElement>(selector: string): T {
  const element = document.querySelector<T>(selector)
  if (!element) throw new Error('找不到 ' + selector)
  return element
}
const click = async (selector: string) => {
  get(selector).click()
  await nextTick()
}
async function input(value: string) {
  const box = get<HTMLTextAreaElement>('.composer textarea')
  box.value = value
  box.dispatchEvent(new Event('input', { bubbles: true }))
  await nextTick()
  return box
}

function reply(status: Status = 'answered'): Reply {
  const text = '如果资料齐全，可以开始申请。'
  const unknown = '目前还不知道处理时长，需要进一步核实。'
  const clarify = '请问您使用的是什么设备？'
  const content = { answered: text, unknown, clarify, partial: text + '\n' + unknown }
  const hasSource = status === 'answered' || status === 'partial'
  const parts: Reply['parts'] = []
  if (hasSource) parts.push({ status: 'answered', reason_code: 'ok', claims: [{ text, refs: ['E9'] }] })
  if (status !== 'answered') {
    parts.push({ status: status === 'clarify' ? 'clarify' : 'unknown', reason_code: 'missing_evidence', claims: [] })
  }
  return {
    request_id: 'request-1', status, copy_text: content[status], kb_version: 'kb-test',
    diagnostics: { variant: 'A2', elapsed_ms: 1150, retrieval_rounds: 2, generation_calls: 1,
      embedding_tokens: 18, input_tokens: 890, output_tokens: 54, degraded: false,
      supplement_stop: 'resolved', added_evidence: 1 },
    parts,
    sources: hasSource ? [{
      id: 'E9', doc_id: 'TEST', doc_version: 'v1', heading_path: ['申请指南', '条件'],
      line: 26, original: text,
    }] : [],
  }
}
beforeEach(async () => {
  query.mockReset()
  writeText.mockReset()
  Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { value: vi.fn(), configurable: true })
  vi.stubGlobal('fetch', (url: string, init: RequestInit) => {
    if (url === '/readyz') return Promise.resolve(Response.json({ status: 'ready' }))
    if (url === '/api/v1/ask') return query(url, init)
    throw new Error('未授权的请求')
  })
  document.body.innerHTML = '<div id="root"></div>'
  app = createApp(App)
  app.mount('#root')
  await vi.waitFor(() => expect(get('.health').textContent).toContain('服务就绪'))
})

afterEach(() => {
  app.unmount()
  vi.unstubAllGlobals()
  document.body.innerHTML = ''
})

describe('工作台提问', () => {
  it('拒绝空输入和超过 1000 字的问题，中文输入法确认与换行不触发提交', async () => {
    for (const value of ['  ', '字'.repeat(1001)]) {
      await input(value)
      expect(get<HTMLButtonElement>('.submit').disabled).toBe(true)
    }
    const box = await input(' 测试问题 ')
    for (const option of [{ isComposing: true }, { shiftKey: true }]) {
      box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ...option }))
    }
    expect(query).not.toHaveBeenCalled()
    query.mockResolvedValueOnce(Response.json(reply()))
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }))
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    expect(query).toHaveBeenCalledTimes(1)
    expect(query.mock.calls[0][1]).toMatchObject({ method: 'POST', body: JSON.stringify({ question: '测试问题' }) })
  })

  it('切换示例、查询、点击出处，展示真实原文而非执行 HTML', async () => {
    const previous = get('.sample').textContent
    await click('.suggestions-heading button')
    expect(get('.sample').textContent).not.toEqual(previous)
    const data = reply()
    data.sources[0].original = '**答复：** <img src="secret">'
    query.mockResolvedValueOnce(Response.json(data))
    await click('.sample')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    await click('button.citation')
    expect(get('.sources article.selected').id).toBe('source-E9')
    expect(get('.sources').textContent).toContain('第 26 行')
    expect(get('blockquote').innerHTML).toContain('&lt;img')
    expect(get('blockquote').textContent).toBe('答复： <img src="secret">')
    expect(get('.diagnostics').textContent).toContain('补查完成 · 新增 1 行')
    expect(document.activeElement).toBe(get('#source-E9'))
  })

  it('缺失出处时不提供复制操作', async () => {
    const data = reply()
    data.sources = []
    query.mockResolvedValueOnce(Response.json(data))
    await click('.sample')
    await vi.waitFor(() => expect(get('[role=alert]').textContent).toContain('引用不完整'))
    expect(document.querySelector('.reply')).toBeNull()
  })

  it('区分补查预算不足与服务中断，不展示上游异常原文', async () => {
    query.mockResolvedValueOnce(Response.json({ reason_code: 'budget_exhausted', message: '敏感错误详情' }, { status: 503 }))
    await click('.sample')
    await vi.waitFor(() => expect(get('[role=alert]').textContent).toContain('拆开'))
    expect(document.body.textContent).not.toContain('敏感错误详情')
    expect(document.querySelector('.reply')).toBeNull()
  })

  it('取消后抛弃迟到结果，不允许它覆盖正在展示的答案', async () => {
    let late!: (res: Response) => void
    query.mockReturnValueOnce(new Promise(resolve => late = resolve))
    await click('.sample')
    const request = query.mock.calls[0][1]
    await click('.notice button')
    expect(request?.signal?.aborted).toBe(true)
    query.mockResolvedValueOnce(Response.json(reply('clarify')))
    await click('.submit')
    await vi.waitFor(() => expect(get('.badge').textContent).toBe('需要澄清'))
    late(Response.json(reply('answered')))
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(get('.badge').textContent).toBe('需要澄清')
    expect(document.querySelectorAll('.entry')).toHaveLength(1)
  })

  it('新问题与失败立即撤掉旧回复，支持限流提示与用原问题重试', async () => {
    query.mockResolvedValueOnce(Response.json(reply()))
      .mockResolvedValueOnce(new Response('敏感错误详情', { status: 429 }))
      .mockResolvedValueOnce(Response.json(reply('unknown')))
    await click('.sample')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    await click('.new')
    expect(document.querySelector('.reply')).toBeNull()
    await click('.sample:nth-child(2)')
    await vi.waitFor(() => expect(get('[role=alert]').textContent).toContain('频繁'))
    expect(document.body.textContent).not.toContain('敏感错误详情')
    expect(document.querySelector('.reply')).toBeNull()
    await click('[role=alert] button')
    await vi.waitFor(() => expect(get('.badge').textContent).toBe('待核实'))
    expect(query.mock.calls[2][1]?.body).toBe(query.mock.calls[1][1]?.body)
  })

  it('修改问题与历史回看不发起多余请求，允许清空记录', async () => {
    query.mockResolvedValueOnce(Response.json(reply('clarify')))
    await input('帮我看一下')
    await click('.submit')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    await click('.reply footer .text-button')
    expect(get<HTMLTextAreaElement>('textarea').value).toBe('帮我看一下')
    await click('.entry')
    expect(get('.body').textContent).toContain('设备')
    expect(query).toHaveBeenCalledTimes(1)
    await click('.recent-label button')
    expect(document.querySelector('.entry')).toBeNull()
    expect(localStorage.length).toBe(0)
  })
})

describe('纯净复制', () => {
  it.each(['answered', 'partial', 'unknown', 'clarify'] as const)('只复制服务端最终话术，状态 %s', async status => {
    const data = reply(status)
    query.mockResolvedValueOnce(Response.json(data))
    await click('.sample')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    if (status === 'unknown') expect(get('.reply .primary').textContent).toContain('复制核实话术')
    if (status === 'clarify' || status === 'unknown') expect(document.querySelector('button.citation')).toBeNull()
    await click('.reply .primary')
    expect(writeText).toHaveBeenCalledWith(data.copy_text)
    expect(get('.reply .primary').textContent).toContain('已复制')
  })

  it('剪贴板授权失败后只展示可手动复制的纯文本', async () => {
    const data = reply('partial')
    writeText.mockRejectedValueOnce(new Error('denied'))
    query.mockResolvedValueOnce(Response.json(data))
    await click('.sample')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    await click('.reply .primary')
    expect(get<HTMLTextAreaElement>('.manual textarea').value).toBe(data.copy_text)
  })
})
