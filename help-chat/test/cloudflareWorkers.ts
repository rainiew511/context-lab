/** A stand-in for the runtime module `cloudflare:workers` in Node tests: the Durable Object base class keeps ctx and env. */
export class DurableObject<Env = unknown> {
  constructor(
    protected readonly ctx: DurableObjectState,
    protected readonly env: Env,
  ) {}
}
