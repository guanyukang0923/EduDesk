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

interface Claim {
  text: string
  refs: string[]
  shared_targets?: number[]
}

export interface Reply {
  request_id: string
  status: Status
  kb_version: string
  copy_text: string
  parts: {
    target: number
    text: string
    status: 'answered' | 'unknown' | 'clarify'
    reason_code: string
    claims: Claim[]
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
    const failure = [429, 503].includes(response.status) ? await response.json().catch(() => null) : null
    if (response.status === 429 && failure?.reason_code === 'demo_limit') {
      throw new Error('本次演示可用提问次数已用完，请联系演示负责人。')
    }
    if (failure?.reason_code === 'budget_exhausted') {
      throw new Error('本次查询超出处理上限，请修改问题，拆开后再试。')
    }
    throw new Error(errors[response.status] ?? '查询失败，请稍后重试。')
  }
  const data: Reply = await response.json()
  if (!['answered', 'unknown', 'partial', 'clarify'].includes(data.status)
    || !data.copy_text?.trim() || !Array.isArray(data.sources) || !Array.isArray(data.parts)
    || !data.diagnostics || !data.request_id || !data.kb_version || !data.parts.length) {
    throw new Error('未获取到可用回复，请重试。')
  }
  try {
    annotatedLines(data)
  } catch {
    throw new Error('回复的引用不完整，请重试。')
  }
  return data
}

// 与后端相同，只合并同文同源、按顺序完整覆盖的相邻答复。旧版没有共享标记。
function covers(long: Claim[], short: Claim[]) {
  let cursor = 0
  for (const row of long) {
    const other = short[cursor]
    if (row.text !== other.text || row.refs.join() !== other.refs.join()) continue
    const shared = row.shared_targets
    if (shared || other.shared_targets) {
      if (!shared?.length || shared.join() !== other.shared_targets?.join()) continue
    }
    if (++cursor === short.length) return true
  }
  return false
}

function requireMatch(valid: boolean): asserts valid {
  if (!valid) throw new Error('话术与结论不一致')
}

// 单次按顺序消费服务端话术。任何多出、遗漏或被调换的行都不进入可复制状态。
export function annotatedLines(reply: Reply) {
  const sources = new Map(reply.sources.map(source => [source.id, source]))
  requireMatch(sources.size === reply.sources.length &&
    reply.sources.every(s => !!s.original?.trim() && !!s.heading_path?.length))

  const statuses = new Set(reply.parts.map(p => p.status))
  const expected = statuses.size === 1 ? reply.parts[0].status
    : statuses.has('answered') ? 'partial' : 'clarify'
  requireMatch(reply.status === expected)
  const copy = reply.copy_text.split('\n')
  const result: { text: string; refs: Source[] }[] = []
  let pending: Claim[] = []

  function publish(claims: Claim[]) {
    for (const claim of claims) {
      requireMatch(copy[result.length] === claim.text)
      result.push({ text: claim.text, refs: claim.refs.map(id => sources.get(id)!) })
    }
  }

  for (const part of reply.parts) {
    const { text, claims, status, target } = part
    requireMatch(Number.isInteger(target) && target > 0 && !!text.trim() && Array.isArray(claims))
    requireMatch(claims.every(c => !!c.text.trim() && Array.isArray(c.refs) &&
      c.refs.length > 0 && c.refs.every(id => sources.has(id))))
    const rows = claims.map(c => c.text)
    if (status === 'answered') {
      requireMatch(text === rows.join('\n'))
      if (!pending.length || covers(claims, pending)) pending = claims
      else if (!covers(pending, claims)) {
        publish(pending)
        pending = claims
      }
      continue
    }

    publish(pending)
    pending = []
    // 个案查询可在首行能力说明后附带有出处的自查指引。
    const [notice] = text.split('\n')
    requireMatch((status === 'unknown' || status === 'clarify') &&
      !!notice.trim() && text === [notice, ...rows].join('\n'))
    const ordinal = '关于第 ' + target + ' 个问题，'
    const prefixes = ['', ordinal, ordinal + ordinal, '至于您问的具体数值，']
    const line = copy[result.length]
    requireMatch(prefixes.some(prefix => line === prefix + notice))
    result.push({ text: line, refs: [] })
    publish(claims)
  }
  publish(pending)
  requireMatch(result.length === copy.length)
  return result
}
