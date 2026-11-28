import { describe, it, before } from 'node:test';
import assert from 'node:assert/strict';
import { pathToFileURL } from 'url';

let isEntrypoint;

before(async () => {
    process.env.NODE_ENV = 'test';
    ({ isEntrypoint } = await import('../server.js'));
});

describe('server entrypoint detection', () => {
    it('matches the URL form of the supplied entrypoint', () => {
        const entry = '/tmp/server.js';
        assert.equal(isEntrypoint(entry, pathToFileURL(entry).href), true);
    });

    // The original bug only showed up on Linux, where process.argv[1] starts
    // with `/`. Windows cannot simulate a POSIX absolute path via pathToFileURL.
    it('recognises a POSIX entrypoint (Linux hosts such as Render)', { skip: process.platform === 'win32' }, () => {
        assert.equal(
            isEntrypoint('/opt/render/project/src/server.js', 'file:///opt/render/project/src/server.js'),
            true,
        );
    });

    it('recognises a Windows entrypoint with spaces', () => {
        assert.equal(
            isEntrypoint('C:\\fake news\\Fake-exposer\\server.js', 'file:///C:/fake%20news/Fake-exposer/server.js'),
            true,
        );
    });

    it('does not treat a different module as the entrypoint', () => {
        assert.equal(
            isEntrypoint('/opt/render/project/src/test.js', 'file:///opt/render/project/src/server.js'),
            false,
        );
        assert.equal(isEntrypoint('', 'file:///opt/render/project/src/server.js'), false);
    });
});
