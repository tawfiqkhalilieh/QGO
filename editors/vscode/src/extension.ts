import * as os from 'os';
import * as path from 'path';
import * as fs from 'fs';
import * as vscode from 'vscode';
import {
  LanguageClient,
  LanguageClientOptions,
  ServerOptions,
} from 'vscode-languageclient/node';

let client: LanguageClient | undefined;

function resolveServerCommand(): string {
  const cfg = vscode.workspace.getConfiguration('qgo');
  const configured = cfg.get<string>('serverPath');
  if (configured && configured.trim().length > 0) {
    return configured.trim();
  }
  const homeBin = path.join(
    os.homedir(),
    '.qgo',
    'bin',
    process.platform === 'win32' ? 'qgo.exe' : 'qgo'
  );
  if (fs.existsSync(homeBin)) {
    return homeBin;
  }
  return 'qgo';
}

export function activate(context: vscode.ExtensionContext): void {
  const command = resolveServerCommand();
  const serverOptions: ServerOptions = {
    command,
    args: ['lsp', '--stdio'],
  };

  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: 'file', language: 'qgo' }],
    synchronize: {
      fileEvents: vscode.workspace.createFileSystemWatcher('**/*.qg'),
    },
  };

  client = new LanguageClient(
    'qgoLanguageServer',
    'QGo Language Server',
    serverOptions,
    clientOptions
  );

  client.start();
  context.subscriptions.push({
    dispose: () => {
      if (client) {
        void client.stop();
      }
    },
  });
}

export function deactivate(): Thenable<void> | undefined {
  if (!client) {
    return undefined;
  }
  return client.stop();
}
