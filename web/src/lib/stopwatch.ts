/** Adds up how long something was on (the page out of focus, a panel open), in ms. */
export class Stopwatch {
  private total = 0
  private since: number | null = null

  set(on: boolean) {
    const now = performance.now()
    if (on && this.since === null) this.since = now
    else if (!on && this.since !== null) {
      this.total += now - this.since
      this.since = null
    }
  }

  /** Back to zero; still running if it was on. */
  restart() {
    this.total = 0
    if (this.since !== null) this.since = performance.now()
  }

  read(): number {
    return Math.round(this.total + (this.since === null ? 0 : performance.now() - this.since))
  }
}
