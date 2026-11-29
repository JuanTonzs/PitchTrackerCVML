const STEPS = ['Upload', 'Mark the field', 'Results']

/** The three stages are a real sequence, so they are numbered. */
export function Steps({ current }: { current: 0 | 1 | 2 }) {
  return (
    <ol className="flex flex-wrap gap-x-8 gap-y-1" aria-label="Steps">
      {STEPS.map((label, i) => {
        const active = i === current
        return (
          <li
            key={label}
            aria-current={active ? 'step' : undefined}
            className={`flex items-baseline gap-2 border-b-2 pb-1 ${
              active ? 'border-board text-ink' : 'border-transparent text-ink-soft'
            }`}
          >
            <span className="font-display text-2xl leading-none font-bold">{i + 1}</span>
            <span className={active ? 'font-bold' : ''}>{label}</span>
          </li>
        )
      })}
    </ol>
  )
}
