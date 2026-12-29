export type Status = 'answered' | 'unknown' | 'clarify' | 'partial'

export interface Source {
  id: string
  doc_id: string
  doc_version: string
  heading_path: string[]
  line: number
  original: string
}

interface Diagnostics {
  variant: string
  elapsed_ms: number
  generation_calls: number
  retrieval_rounds: number
  embedding_tokens: number | null
  input_tokens: number | null
  output_tokens: number | null
  degraded: boolean
  embedding_ms?: number | null
  generation_ms?: number | null
  supplement_stop?: string | null
  added_evidence?: number
}

export interface Reply {
  request_id: string
  status: Status
  kb_version: string
  copy_text: string
  parts: {
    status: 'answered' | 'unknown' | 'clarify'
    reason_code: string
    claims: { text: string; refs: string[] }[]
  }[]
  sources: Source[]
  diagnostics: Diagnostics
}

const errors: Record<number, string> = {
  422: '请检查问题长度，或将多个问题分开提问。',
  429: '提问较频繁，请稍等片刻再试。',
  502: '本次回复未通过校验，请重试。',
  503: '知识库服务暂时不可用，请稍后重试。',
  504: '查询超时，请重试。',
}

export async function ask(question: string, signal: AbortSignal): Promise<Reply> {
  const response = await fetch('/api/v1/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
    signal,
  })
  if (!response.ok) {
    // 仅识别约定好的业务错误码，任何上游异常详情均不在页面回显。
    const failure = response.status === 503 ? await response.json().catch(() => null) : null
    if (failure?.reason_code === 'budget_exhausted') {
      throw new Error('本次查询超出处理上限，请修改问题，拆开后再试。')
    }
    throw new Error(errors[response.status] ?? '查询失败，请稍后重试。')
  }
  const data: Reply = await response.json()
  if (!['answered', 'unknown', 'partial', 'clarify'].includes(data.status)
    || !data.copy_text?.trim() || !Array.isArray(data.sources) || !Array.isArray(data.parts)
    || !data.diagnostics || !data.request_id || !data.parts.length) {
    throw new Error('未获取到可用回复，请重试。')
  }
  const sources = new Set(data.sources.filter(s => s.original?.trim() && s.heading_path?.length).map(s => s.id))
  if ((['answered', 'partial'].includes(data.status) && !data.parts.some(p => p.status === 'answered'))
    || sources.size !== data.sources.length
    || data.parts.some(part => !Array.isArray(part.claims)
      || (part.status === 'answered' && !part.claims.length)
      || part.claims.some(c => !c.refs?.length || c.refs.some(id => !sources.has(id))))) {
    throw new Error('回复的引用不完整，请重试。')
  }
  return data
}

// 展示和复制都以服务端最终话术为准。只为能精确匹配的完整行附加已发布的引用。
export function annotatedLines(reply: Reply) {
  const claims = reply.parts.flatMap(part => part.claims)
  return reply.copy_text.split('\n').map(text => {
    const refs = new Set(claims.filter(c => c.text === text).flatMap(c => c.refs))
    return { text, refs: reply.sources.filter(source => refs.has(source.id)) }
  })
}
