import type { Metadata } from 'next'
import '@fontsource/barlow-condensed/500.css'
import '@fontsource/barlow-condensed/700.css'
import '@fontsource/atkinson-hyperlegible/400.css'
import '@fontsource/atkinson-hyperlegible/700.css'
import './globals.css'

export const metadata: Metadata = {
  title: 'Pitch Tracker',
  description: 'Upload a bullpen clip to see the ball’s path, its speed, and a guess at the pitch.',
}

export default function RootLayout({ children }: LayoutProps<'/'>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
