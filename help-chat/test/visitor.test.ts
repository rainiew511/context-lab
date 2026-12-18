import { describe, expect, it } from 'vitest';
import { visitorAddress, visitorKey } from '../src/visitor';

describe('who counts as one visitor', () => {
  it('keeps a whole IPv4 address', () => {
    expect(visitorAddress('203.0.113.7')).toBe('203.0.113.7');
    expect(visitorAddress('::ffff:203.0.113.7')).toBe('203.0.113.7');
  });

  it('keeps the first 64 bits of an IPv6 address, however it is written', () => {
    const block = '2001:db8:1:2::/64';
    expect(visitorAddress('2001:db8:1:2::a')).toBe(block);
    expect(visitorAddress('2001:0DB8:0001:0002:ffff:0:0:1')).toBe(block);
    expect(visitorAddress('2001:db8:1:2:3:4:5:6%eth0')).toBe(block);
    expect(visitorAddress('2001:db8::1')).toBe('2001:db8:0:0::/64');
    expect(visitorAddress('::1')).toBe('0:0:0:0::/64');
    expect(visitorAddress('2001:db8:1:3::a')).not.toBe(block);
  });

  it('leaves text that is not an IPv6 address as it is', () => {
    expect(visitorAddress('unknown')).toBe('unknown');
    expect(visitorAddress('1:2:3')).toBe('1:2:3');
  });

  it('names a visitor by a hash, the same for the same block', async () => {
    const key = await visitorKey('2001:db8:1:2::a');
    expect(key).toMatch(/^[0-9a-f]{32}$/);
    expect(await visitorKey('2001:db8:1:2:ffff::9')).toBe(key);
    expect(await visitorKey('2001:db8:1:3::a')).not.toBe(key);
  });
});
