import {
  Calculator, CalendarDays, FileText, Layers, Mic, MonitorPlay, ShieldCheck, Users,
} from '@lucide/vue'

// 首页和结果页共用同一组题。展示内容就是发给问答接口的完整问题。
export const featured = [
  { id: 'single', label: '单条知识问答', icon: FileText, color: 'blue',
    question: '排课预览里有一节教师冲突，能先发布其他课吗？' },
  { id: 'multiple', label: '多条知识综合', icon: Layers, color: 'violet',
    question: '同学说听不到我，但麦克风是绿色的。怎么确认声音传过去了？' },
  { id: 'unknown', label: '知识不足拒答', icon: ShieldCheck, color: 'orange',
    question: '课程回放可以保存多久？' },
  { id: 'reasoning', label: '条件推理', icon: Calculator, color: 'teal',
    question: '基础版一个班已有59名学生和2位老师，还能再加1名学生吗？' },
] as const

export type Scenario = typeof featured[number]['id']

export const groups = [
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
