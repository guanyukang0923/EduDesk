// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createApp, nextTick, type App as VueApp } from 'vue'
import App from '../src/App.vue'
import { annotatedLines, type Reply, type Status } from '../src/api'

const writeText = vi.fn()
const query = vi.fn<typeof fetch>()
const scenarios = ['单条知识问答', '多条知识综合', '知识不足拒答', '条件推理']
const scenarioNav = 'nav[aria-label="继续体验其他问答场景"]'
let app: VueApp
let requestNumber = 0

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

function featuredQuestions() {
  return [...document.querySelectorAll<HTMLElement>('.example .example-question')].map(el => el.textContent.trim())
}

function scenarioButtons(current: number) {
  const buttons = [...get(scenarioNav).querySelectorAll('button')]
  expect(buttons.map(button => button.textContent.trim())).toEqual(scenarios)
  expect(buttons.filter(button => button.getAttribute('aria-current') === 'true')).toEqual([buttons[current]])
  return buttons
}

function reply(status: Status = 'answered'): Reply {
  const text = '如果资料齐全，可以开始申请。'
  const unknown = '目前还不知道处理时长，需要进一步核实。'
  const clarify = '请问您使用的是什么设备？'
  const content = { answered: text, unknown, clarify, partial: text + '\n' + unknown }
  const hasSource = status === 'answered' || status === 'partial'
  const parts: Reply['parts'] = []
  if (hasSource) parts.push({ target: 1, text, status: 'answered', reason_code: 'ok', claims: [{ text, refs: ['E9'] }] })
  if (status !== 'answered') {
    parts.push({ target: parts.length + 1, text: status === 'clarify' ? clarify : unknown,
      status: status === 'clarify' ? 'clarify' : 'unknown', reason_code: 'missing_evidence', claims: [] })
  }
  return {
    request_id: `request-${++requestNumber}`, status, copy_text: content[status], kb_version: 'kb-test',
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

// jsdom 未实现原生对话框的打开和关闭方法。
HTMLDialogElement.prototype.showModal ??= function () { this.open = true }
HTMLDialogElement.prototype.close ??= function () { this.open = false }

beforeEach(async () => {
  requestNumber = 0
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

describe('示例提问', () => {
  it('首页固定展示四个场景，切换时只提交对应题目，连点和点击当前场景不会重复提交', async () => {
    let buttons = [...document.querySelectorAll<HTMLButtonElement>('button.example')]
    expect(buttons).toHaveLength(4)
    buttons.forEach((button, index) => expect(button.textContent).toContain(scenarios[index]))
    expect(get('.landing').textContent).not.toContain('换一批')
    const questions = featuredQuestions()
    expect(questions).toHaveLength(4)
    expect(questions).not.toContain('')
    expect(new Set(questions).size).toBe(4)
    expect(query).not.toHaveBeenCalled()

    for (const [index, question] of questions.entries()) {
      query.mockResolvedValueOnce(Response.json(reply(index === 2 ? 'unknown' : 'answered')))
      buttons[index].click()
      buttons[index].click()
      await nextTick()
      expect(document.querySelector('.reply')).toBeNull()
      await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
      expect(get('.results h1').textContent).toBe(question)
      expect(document.activeElement).toBe(get('.results h1'))
      expect(query.mock.calls[index][1]?.body).toBe(JSON.stringify({ question }))
      buttons = scenarioButtons(index)
      buttons[index].click()
      expect(query).toHaveBeenCalledTimes(index + 1)
    }
    await click('.new')
    expect(document.querySelector(scenarioNav)).toBeNull()
    expect(featuredQuestions()).toEqual(questions)
  })

  it('更多示例按原四组列出十二道题，选题后关闭弹窗并按普通问题查询', async () => {
    const featured = featuredQuestions()
    const more = [...get('.landing').querySelectorAll('button')].find(button => button.textContent.trim() === '更多示例')
    if (!more) throw new Error('找不到更多示例按钮')
    more.click()
    await nextTick()
    const dialog = get<HTMLDialogElement>('dialog[open]')
    const groups = [...dialog.querySelectorAll('.example-group')]
    expect(groups.map(group => group.querySelector('h3')?.textContent?.trim())).toEqual([
      '套餐与功能', '课程管理', '回放与权限', '音视频排查',
    ])
    const buttons = groups.flatMap(group => {
      const items = [...group.querySelectorAll('button')]
      expect(items).toHaveLength(3)
      return items
    })
    expect(new Set(buttons.map(item => item.textContent.trim())).size).toBe(12)
    expect(query).not.toHaveBeenCalled()

    const target = buttons.find(item => featured.includes(item.textContent.trim())) ?? buttons[11]
    const question = target.textContent.trim()
    query.mockResolvedValueOnce(Response.json(reply()))
    target.click()
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    expect(document.querySelector('dialog[open]')).toBeNull()
    expect(document.activeElement).toBe(get('.results h1'))
    expect(query).toHaveBeenCalledTimes(1)
    expect(query.mock.calls[0][1]?.body).toBe(JSON.stringify({ question }))
    expect(document.querySelector(scenarioNav)).toBeNull()
  })

  it('手动输入与卡片相同的问题不展示场景导航，回看历史时保留各自的入口', async () => {
    const manual = get('.example-question').textContent.trim()
    query.mockResolvedValueOnce(Response.json(reply())).mockResolvedValueOnce(Response.json(reply()))
    await input(manual)
    await click('.submit')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    expect(document.querySelector(scenarioNav)).toBeNull()
    await click('.new')
    await click('.example:nth-child(2)')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    scenarioButtons(1)

    await click('.entry:nth-child(2)')
    expect(get('.results h1').textContent).toBe(manual)
    expect(document.querySelector(scenarioNav)).toBeNull()
    await click('.entry')
    scenarioButtons(1)
    expect(query).toHaveBeenCalledTimes(2)
  })

  it('同题从不同入口重提时只保留最新一条，回看时沿用最后一次入口', async () => {
    const text = featuredQuestions()[0]
    for (const fromCard of [true, false, true]) {
      query.mockResolvedValueOnce(Response.json(reply()))
      if (fromCard) await click('.example')
      else {
        await input(text)
        await click('.submit')
      }
      await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
      expect(document.querySelectorAll('.entry')).toHaveLength(1)
      await click('.new')
      await click('.entry')
      expect(get('.results h1').textContent).toBe(text)
      expect(!!document.querySelector(scenarioNav)).toBe(fromCard)
      await click('.new')
    }
    expect(query).toHaveBeenCalledTimes(3)
  })
})

describe('工作台提问', () => {
  it('公开体验沿用服务端字数上限，累计额度用完时不提示稍后再试', async () => {
    app.unmount()
    vi.stubGlobal('fetch', (url: string, init: RequestInit) => url === '/readyz'
      ? Promise.resolve(Response.json({ status: 'ready', question_limit: 300 })) : query(url, init))
    app = createApp(App)
    app.mount('#root')
    await vi.waitFor(() => expect(get('.health').textContent).toContain('服务就绪'))
    await input('字'.repeat(300) + '👋')
    expect(get('.hint').textContent).toContain('301 / 300')
    expect(get<HTMLButtonElement>('.submit').disabled).toBe(true)
    await input('字'.repeat(299) + '👋')
    query.mockResolvedValueOnce(Response.json({ reason_code: 'demo_limit', message: '内部详情' }, { status: 429 }))
    await click('.submit')
    await vi.waitFor(() => expect(get('[role="alert"]').textContent).toContain('提问次数已用完'))
    expect(document.body.textContent).not.toContain('内部详情')
  })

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

  it('查询示例后点击出处，展示真实原文而非执行 HTML', async () => {
    const data = reply()
    data.sources[0].original = '**答复：** <img src="secret">'
    query.mockResolvedValueOnce(Response.json(data))
    await click('.example')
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
    await click('.example')
    await vi.waitFor(() => expect(get('[role=alert]').textContent).toContain('引用不完整'))
    expect(document.querySelector('.reply')).toBeNull()
  })

  it('区分补查预算不足与服务中断，不展示上游异常原文', async () => {
    query.mockResolvedValueOnce(Response.json({ reason_code: 'budget_exhausted', message: '敏感错误详情' }, { status: 503 }))
    await click('.example')
    await vi.waitFor(() => expect(get('[role=alert]').textContent).toContain('拆开'))
    expect(document.body.textContent).not.toContain('敏感错误详情')
    expect(document.querySelector('.reply')).toBeNull()
  })

  it('取消后抛弃迟到结果，不允许它覆盖正在展示的答案', async () => {
    let late!: (res: Response) => void
    query.mockReturnValueOnce(new Promise(resolve => late = resolve))
    await click('.example')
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
    expect(document.querySelector(scenarioNav)).toBeNull()
  })

  it('新问题与失败立即撤掉旧回复，支持限流提示与用原问题重试', async () => {
    query.mockResolvedValueOnce(Response.json(reply()))
      .mockResolvedValueOnce(new Response('敏感错误详情', { status: 429 }))
      .mockResolvedValueOnce(Response.json(reply('unknown')))
    await click('.example')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    await click('.new')
    expect(document.querySelector('.reply')).toBeNull()
    await click('.example:nth-child(2)')
    await vi.waitFor(() => expect(get('[role=alert]').textContent).toContain('频繁'))
    expect(document.body.textContent).not.toContain('敏感错误详情')
    expect(document.querySelector('.reply')).toBeNull()
    await click('[role=alert] button')
    await vi.waitFor(() => expect(get('.badge').textContent).toBe('待核实'))
    expect(query.mock.calls[2][1]?.body).toBe(query.mock.calls[1][1]?.body)
    scenarioButtons(1)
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
    expect(document.querySelector('.reply .primary')).toBeNull()
    expect(document.querySelector('.results')).toBeNull()
    expect(localStorage.length).toBe(0)
  })

  it('新查询返回不同知识版本时不允许继续打开旧回复', async () => {
    const newer = { ...reply(), request_id: 'req-new', kb_version: 'kb-new' }
    query.mockResolvedValueOnce(Response.json(reply())).mockResolvedValueOnce(Response.json(newer))
    await click('.example')
    await vi.waitFor(() => expect(get('.diagnostics').textContent).toContain('kb-test'))
    const old = get('.entry').textContent
    await click('.new')
    await click('.example:nth-child(2)')
    await vi.waitFor(() => expect(get('.diagnostics').textContent).toContain('kb-new'))
    expect(document.querySelectorAll('.entry')).toHaveLength(1)
    expect(get('.entry').textContent).not.toEqual(old)
  })
})

describe('纯净复制', () => {
  it.each(['增加无据结论', '删掉未知项', '篡改子问结论', '添加不匹配的子问编号'])('%s 时不发布回答', async kind => {
    const data = reply('partial')
    if (kind === '增加无据结论') data.copy_text += '\n当天即可完成。'
    if (kind === '删掉未知项') data.copy_text = data.parts[0].text
    if (kind === '篡改子问结论') data.parts[0].text = '无需申请。'
    if (kind === '添加不匹配的子问编号') data.copy_text = data.copy_text.replace('\n', '\n关于第 3 个问题，')
    query.mockResolvedValueOnce(Response.json(data))
    await click('.example')
    await vi.waitFor(() => expect(get('[role=alert]').textContent).toContain('引用不完整'))
    expect(document.querySelector('.reply')).toBeNull()
  })

  it.each(['至于您问的具体数值，', '关于第 2 个问题，', '关于第 2 个问题，关于第 2 个问题，'])('保留未回答行的前缀 %s', prefix => {
    const data = reply('partial')
    data.copy_text = data.copy_text.replace('\n', '\n' + prefix)
    expect(annotatedLines(data)[1]).toEqual({ text: prefix + data.parts[1].text, refs: [] })
  })

  it('相同文字按顺序引用各自的出处', () => {
    const data = reply()
    const [part] = data.parts
    data.sources.push({ ...data.sources[0], line: 51, id: 'E12' })
    data.parts.push({ ...part, target: 2, claims: [{ text: part.text, refs: ['E12'] }] })
    data.copy_text += '\n' + part.text
    expect(annotatedLines(data).map(row => row.refs.map(s => s.id))).toEqual([['E9'], ['E12']])
    data.copy_text = part.text
    expect(() => annotatedLines(data)).toThrow()
  })

  it('同文同源共享结论按完整答复的顺序显示', () => {
    const data = reply()
    const [part] = data.parts
    part.claims[0].shared_targets = [1, 2]
    data.copy_text = '请先核对资料。\n' + part.text
    data.parts.push({ ...part, target: 2, text: data.copy_text,
      claims: [{ text: '请先核对资料。', refs: ['E9'] }, ...part.claims] })
    expect(annotatedLines(data).map(row => row.text).join('\n')).toBe(data.copy_text)
  })

  it('自查入口有单独引用，不能隐去实际记录未知的说明', () => {
    const data = reply('unknown')
    const [part] = data.parts
    const guide = '您可以在申请页面查看当前进度。'
    data.sources = reply().sources
    data.copy_text = part.text += '\n' + guide
    part.claims = [{ text: guide, refs: ['E9'] }]
    expect(annotatedLines(data).map(row => row.refs.length)).toEqual([0, 1])
    data.copy_text = guide
    expect(() => annotatedLines(data)).toThrow()
  })
  it.each(['answered', 'partial', 'unknown', 'clarify'] as const)('只复制服务端最终话术，状态 %s', async status => {
    const data = reply(status)
    query.mockResolvedValueOnce(Response.json(data))
    await click('.example')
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
    await click('.example')
    await vi.waitFor(() => expect(get('.reply')).toBeTruthy())
    await click('.reply .primary')
    expect(get<HTMLTextAreaElement>('.manual textarea').value).toBe(data.copy_text)
  })
})
