// What the owner is told about an address or a failed connection test. No imports: this file
// is also run on its own by a small node check (see the fix report of Task 13).

export const PUBLIC_HTTPS = "That address isn't public https"
export const PUBLIC_NEO4J = "That address isn't a public encrypted Neo4j address (neo4j+s or bolt+s)"
export const UNREACHABLE_HOST = "That host name can't be found"
export const KB_TEST_FAILED =
  "Couldn't connect to your search server. Check the address and the authorization header."
export const GRAPH_TEST_FAILED =
  "Couldn't connect to your graph. Check the address, user and password."

/** What the server says about an address, in words that match the setup guides. The text after
 *  `field: ` never holds a secret (the server never echoes input), but it is technical, so the
 *  usual refusals are rephrased and anything else is shown as the server wrote it. */
export function addressMessage(kind: 'https' | 'neo4j', text: string): string {
  if (/scheme|non-public|must not contain|ambiguous|has no host|Invalid URL/i.test(text)) {
    return kind === 'https' ? PUBLIC_HTTPS : PUBLIC_NEO4J
  }
  if (/Cannot resolve host|did not resolve/i.test(text)) return UNREACHABLE_HOST
  return text
}

// The texts the server designs for a failed test (eltool/hosting.py, limits.py, pinning.py,
// kb_client.py, graph_client.py) and the server's own fixed sentences. Anything else may be a
// library's or the remote server's words (hosts, error codes, urls) and is never shown.
const DESIGNED: RegExp[] = [
  /^URL scheme '[^']*' is not allowed/,
  /^URL must not contain/,
  /^URL is ambiguous/,
  /^URL has no host/,
  /^Invalid URL: /,
  /^Cannot resolve host '/,
  /^Host '[^']*' (did not resolve|resolved to an invalid address|resolves to a non-public address)/,
  /^Too many /,
  /^The reply from your server was too large/,
  /^Could not verify this connection/,
  /^KB redirected to /,
  /^Expected a list at response_path /,
  /^request_template did not render/,
  /^Couldn't connect to your (search server|graph)\./,
  // a validation message of one of the form's own fields (`headers: ...`), never an input value
  /^(name|endpoint_url|method|top_k|request_template|response_path|id_field|label_field|score_field|headers|enable_dense|enable_lexical|uri|user|password|database|node_label|id_prop|rel_type|rel_prop|name_prop|rel_include|rel_exclude)(\.\d+)?: /,
]

/** The text for a failed connection test: a fixed sentence per kind, unless the server's text is
 *  one of the designed ones above. */
export function testMessage(kind: 'kb' | 'graph', text: string): string {
  const designed = DESIGNED.some(re => re.test(text))
  if (!designed) return kind === 'kb' ? KB_TEST_FAILED : GRAPH_TEST_FAILED
  return addressMessage(kind === 'kb' ? 'https' : 'neo4j', text).slice(0, 300)
}
