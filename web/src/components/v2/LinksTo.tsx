export function LinksTo({ candidateId, links }: { candidateId: string; links: string[] }) {
  return (
    <p data-candidate={candidateId} className="text-xs text-gray-500 break-words">
      {links.length ? `links to ${links.join(', ')}` : 'links to nothing picked so far'}
    </p>
  )
}
