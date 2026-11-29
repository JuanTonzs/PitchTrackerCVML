export const percent = (p: number) => `${Math.round(p * 100)}%`
export const fixed = (v: number, digits = 1) => v.toFixed(digits)
