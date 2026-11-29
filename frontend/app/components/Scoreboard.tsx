import type { Guess } from '../types'
import { percent } from '../lib/format'

interface Props {
  guesses: Guess[] | null
  emptyReason: string
}

/**
 * The one showpiece of the page: the pitch guess, laid out like a ballpark scoreboard.
 * Everything else stays plain so this reads first.
 */
export function Scoreboard({ guesses, emptyReason }: Props) {
  const top = guesses?.[0]
  const second = guesses?.[1]
  const closeCall = top && second && top.probability - second.probability < 0.15

  return (
    <div className="bg-board p-2 text-chalk">
      <div className="border border-chalk/50 p-5 md:p-6">
        {top && guesses ? (
          <>
            <p className="text-chalk/80">Best guess</p>
            <p
              className="mt-1 font-display text-8xl leading-none font-bold"
              aria-label={`${top.name}, ${percent(top.probability)}`}
            >
              {top.code}
            </p>
            <p className="mt-2 text-2xl font-bold">{top.name}</p>
            {closeCall && second && (
              <p className="mt-1 text-chalk/80">
                Close call with {second.name.toLowerCase()}.
              </p>
            )}
            <ul className="mt-6 space-y-3" aria-label="Chance of each pitch type">
              {guesses.slice(0, 5).map((g) => (
                <li key={g.code} className="grid grid-cols-[2.5rem_1fr_3rem] items-center gap-3">
                  <span className="font-display text-2xl leading-none font-bold">{g.code}</span>
                  <span className="h-2.5 bg-board-deep" aria-hidden="true">
                    <span
                      className="block h-full bg-chalk"
                      style={{ width: percent(g.probability) }}
                    />
                  </span>
                  <span className="text-right tabular-nums">{percent(g.probability)}</span>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <>
            <p className="font-display text-4xl leading-tight font-bold">No pitch guess yet</p>
            <p className="mt-3">{emptyReason}</p>
          </>
        )}
      </div>
    </div>
  )
}
