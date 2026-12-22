# Chatbot RAG de Xadrez (LangChain + PostgreSQL/pgvector)

Aplicação de linha de comando que responde perguntas sobre xadrez para iniciantes usando **RAG** (*Retrieval-Augmented Generation*). Ela baixa um artigo do WikiHow, transforma o conteúdo em vetores, guarda esses vetores no PostgreSQL e usa um modelo da OpenAI para responder às perguntas do usuário com base apenas no que foi recuperado do banco.

> **Público-alvo:** quem está aprendendo LangChain, RAG e bancos vetoriais e quer um exemplo simples, de ponta a ponta, para executar e estudar.

---

## Sumário

- [O que a aplicação faz](#o-que-a-aplicação-faz)
- [Arquitetura e fluxo](#arquitetura-e-fluxo)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Pré-requisitos](#pré-requisitos)
- [Como executar](#como-executar)
- [Exemplo de uso](#exemplo-de-uso)
- [Configuração](#configuração)
- [Detalhamento do código](#detalhamento-do-código)
- [Tabelas criadas no PostgreSQL](#tabelas-criadas-no-postgresql)
- [Limitações e pontos de atenção](#limitações-e-pontos-de-atenção)

---

## O que a aplicação faz

Ao ser iniciada, a aplicação executa, em ordem:

1. **Carrega a página** `https://pt.wikihow.com/Jogar-Xadrez-para-Iniciantes` e também as páginas linkadas diretamente por ela (profundidade 1).
2. **Extrai o texto** de cada página, removendo tags HTML e mantendo apenas o conteúdo legível.
3. **Divide o texto em pedaços (chunks)** de até 500 tokens, com sobreposição de 50 tokens entre chunks vizinhos.
4. **Gera embeddings** de cada chunk com o modelo `text-embedding-3-small` da OpenAI (vetores de 1536 dimensões).
5. **Armazena os chunks e seus vetores** no PostgreSQL, na coleção `xadrez_wikihow`, usando a extensão pgvector.
6. **Abre um chat no terminal**. Para cada pergunta, o programa:
   - gera o embedding da pergunta;
   - busca no banco os **5 chunks mais semelhantes** (busca por similaridade de cosseno, padrão do PGVector);
   - monta um prompt com esses trechos e a pergunta;
   - envia o prompt ao modelo `gpt-4o-mini` (com `temperature=0`);
   - mostra a resposta.

O prompt instrui o modelo a responder **somente com base no contexto recuperado** e a dizer que não sabe quando a resposta não estiver lá. Essa instrução ajuda a reduzir alucinações.

---

## Arquitetura e fluxo

```
                 ┌──────────────── Fase de ingestão (a cada execução) ────────────────┐
                 │                                                                    │
 WikiHow (HTML) ─▶ RecursiveUrlLoader ─▶ bs4_extractor ─▶ CharacterTextSplitter ─▶ OpenAIEmbeddings ─▶ PGVector (PostgreSQL)
                 │   (baixa a página      (HTML → texto)   (chunks de ~500 tokens)   (text-embedding-3-small)   (add_documents)
                 │    e links diretos)                                                                          │
                 └────────────────────────────────────────────────────────────────────────────────────────────┘
                                                                                                                │
                 ┌──────────────── Fase de perguntas (loop no terminal) ──────────────┐                          │
 Pergunta do usuário ─▶ embedding da pergunta ─▶ similarity_search (k=5) ◀─────────────────────────────────────────┘
                 │                                      │
                 │                                      ▼
                 │                        prompt = instruções + contexto + pergunta
                 │                                      │
                 │                                      ▼
                 │                        ChatOpenAI (gpt-4o-mini) ─▶ resposta no terminal
                 └────────────────────────────────────────────────────────────────────┘
```

Tudo acontece em um único arquivo, `main.py`, do início ao fim.

---

## Estrutura do projeto

```
rag_postgres/
├── main.py            # Código completo da aplicação (ingestão + chatbot)
├── requirements.txt   # Dependências Python com versões fixadas
├── .env.example       # Modelo do arquivo de variáveis de ambiente
├── .env               # Suas credenciais reais (NÃO versionar)
├── .python-version    # Versão do Python usada no projeto (3.12.12)
├── .gitignore         # Ignora .env, ambientes virtuais, caches etc.
└── README.md          # Este arquivo
```

---

## Pré-requisitos

| Requisito | Detalhes |
|-----------|----------|
| **Python** | 3.12 (o projeto indica 3.12.12 no `.python-version`). |
| **PostgreSQL** | Servidor PostgreSQL com a extensão **pgvector** disponível. Pode ser local ou via Docker (veja abaixo). |
| **Chave de API da OpenAI** | Necessária para gerar embeddings e respostas. Crie em <https://platform.openai.com/api-keys>. |
| **Conexão com a internet** | Para baixar a página do WikiHow e acessar a API da OpenAI. |

### Opção A: PostgreSQL com Docker

Se você não tiver um PostgreSQL com pgvector instalado, pode usar a imagem oficial:

```bash
docker run -d \
  --name postgres-rag \
  -e POSTGRES_USER=rag_user \
  -e POSTGRES_PASSWORD=rag_senha \
  -e POSTGRES_DB=rag_db \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

Com esses valores, o `.env` deve ter `DB_USER=rag_user`, `DB_PASSWORD=rag_senha`, `DB_NAME=rag_db`, `DB_HOST=localhost` e `DB_PORT=5432`.

### Opção B: PostgreSQL local (sem Docker)

Se preferir instalar o PostgreSQL direto na máquina, você precisa de duas coisas: o **servidor PostgreSQL** e a extensão **pgvector** para a mesma versão do servidor. Os passos abaixo usam os mesmos valores da Opção A, então o `.env` não muda.

#### Linux (Ubuntu / Debian)

1. Instale o servidor e o pgvector. Troque `16` pela versão que o `apt` oferecer (`apt search postgresql-16` lista as disponíveis):

   ```bash
   sudo apt update
   sudo apt install -y postgresql postgresql-16 postgresql-16-pgvector
   ```

2. Confirme que o servidor está rodando:

   ```bash
   sudo systemctl status postgresql
   ```

   Se não estiver ativo, inicie com `sudo systemctl start postgresql`.

3. Crie o usuário e o banco. Os comandos abaixo rodam como o usuário `postgres`, o administrador do PostgreSQL:

   ```bash
   sudo -u postgres psql -c "CREATE USER rag_user WITH PASSWORD 'rag_senha';"
   sudo -u postgres psql -c "CREATE DATABASE rag_db OWNER rag_user;"
   ```

4. Ative a extensão pgvector no banco. Fazer isso como administrador evita erros de permissão na primeira execução:

   ```bash
   sudo -u postgres psql -d rag_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
   ```

5. Teste a conexão com o usuário da aplicação. O comando pede a senha `rag_senha`:

   ```bash
   psql -h localhost -p 5432 -U rag_user -d rag_db -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
   ```

   Se aparecer uma linha com a versão do pgvector, o banco está pronto. Se o `psql` não existir, ele vem com o pacote `postgresql-client` (`sudo apt install postgresql-client`).

#### macOS (Homebrew)

```bash
brew install postgresql@16 pgvector
brew services start postgresql@16

createuser -s rag_user          # cria o usuário (ele é superusuário, o que é aceitável em ambiente local de estudo)
psql -d postgres -c "ALTER USER rag_user WITH PASSWORD 'rag_senha';"
createdb -O rag_user rag_db
psql -d rag_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

Se o `psql` não for encontrado, adicione o Homebrew ao PATH conforme a mensagem do `brew`, ou reinicie o terminal.

#### Windows

O instalador oficial do PostgreSQL (EnterpriseDB) não inclui o pgvector. A forma mais simples é usar o **WSL2 com Ubuntu** e seguir os passos de Linux acima. Como alternativa, use a Opção A (Docker).

#### Problemas comuns

| Erro | Causa provável | Solução |
|------|----------------|---------|
| `extension "vector" is not available` | O pacote `postgresql-XX-pgvector` não está instalado para a versão do servidor. | Instale o pacote com o número exato da versão do servidor e reinicie o PostgreSQL. |
| `password authentication failed for user "rag_user"` | Senha diferente da que está no `.env`. | Refaça o `ALTER USER ... WITH PASSWORD` com a senha do `.env`. |
| `connection refused` na porta 5432 | Servidor parado, ou outra versão ocupando a porta. | Verifique com `sudo systemctl status postgresql` (Linux) ou `brew services list` (macOS). |
| `permission denied to create extension "vector"` | O usuário da aplicação não tem permissão para criar extensões. | Execute o passo 4 com o usuário `postgres` (como na instrução acima). |

---

## Como executar

### 1. Clone ou acesse a pasta do projeto

```bash
cd rag_postgres
```

### 2. Crie e ative um ambiente virtual

Linux / macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

### 4. Configure o arquivo `.env`

Copie o modelo e preencha com seus dados:

```bash
cp .env.example .env
```

Edite o `.env`:

```env
OPENAI_API_KEY=sk-...
DB_NAME=rag_db
DB_USER=rag_user
DB_PASSWORD=rag_senha
DB_HOST=localhost
DB_PORT=5432
```

> O `.env` contém segredos e já está listado no `.gitignore`. Não o envie para repositórios.

### 5. Execute a aplicação

```bash
python main.py
```

Na primeira execução, o programa baixa a página, gera os embeddings e grava tudo no banco antes de abrir o chat. Isso pode levar alguns segundos e consome créditos da API da OpenAI.

Para sair do chat, digite `sair`, `exit` ou `quit`.

---

## Exemplo de uso

Saída ilustrativa (os números e a resposta variam conforme a página carregada e o modelo):

```
Páginas carregadas: 12
Total de chunks: 45
Chunks inseridos no PostgreSQL

Chatbot de xadrez iniciado. Digite 'sair' para encerrar.

Você: Como o cavalo se movimenta?

Bot: O cavalo se move em forma de "L": duas casas em uma direção e uma casa
na perpendicular. ...

-----------------------------------------------------------------------------
Você: sair
Encerrando o chatbot. Até mais!
```

Perguntas fora do assunto devem receber a resposta de que a informação não está no contexto (por exemplo, *"Qual é a capital da França?"*), conforme a instrução do prompt.

---

## Configuração

### Variáveis de ambiente (`.env`)

| Variável | Obrigatória | Descrição | Exemplo |
|----------|:-----------:|-----------|---------|
| `OPENAI_API_KEY` | Sim | Chave da API da OpenAI, usada para embeddings e para o chat. | `sk-...` |
| `DB_NAME` | Sim | Nome do banco de dados PostgreSQL. | `rag_db` |
| `DB_USER` | Sim | Usuário do banco. | `rag_user` |
| `DB_PASSWORD` | Sim | Senha do usuário. | `rag_senha` |
| `DB_HOST` | Sim | Endereço do servidor PostgreSQL. | `localhost` |
| `DB_PORT` | Sim | Porta do servidor PostgreSQL. | `5432` |

### Parâmetros ajustáveis no código

Todos ficam em `main.py`:

| Parâmetro | Valor atual | Onde | Efeito |
|-----------|-------------|------|--------|
| `url` | WikiHow, xadrez para iniciantes | linha 64 | Página de partida para a ingestão. |
| `max_depth` | `1` | linha 70 | Profundidade de links a seguir. `0` carrega só a página inicial. |
| `chunk_size` | `500` | linha 87 | Tamanho máximo de cada chunk, em tokens. |
| `chunk_overlap` | `50` | linha 87 | Quantidade de tokens repetidos entre chunks vizinhos. |
| `model` (embeddings) | `text-embedding-3-small` | linha 104 | Modelo que gera os vetores. Trocá-lo muda a dimensão dos vetores. |
| `collection_name` | `xadrez_wikihow` | linha 123 | Nome da coleção no banco. Permite manter várias bases no mesmo banco. |
| `k` | `5` | linha 166 | Quantidade de chunks recuperados por pergunta. |
| `model` (chat) | `gpt-4o-mini` | linha 147 | Modelo que gera a resposta final. |
| `temperature` | `0` | linha 147 | Valores baixos deixam as respostas mais previsíveis. |

---

## Detalhamento do código

### `bs4_extractor(html)`
Recebe o HTML bruto de uma página e devolve somente o texto visível, com `BeautifulSoup` (parser `html.parser`). Cada bloco de texto vai para uma linha separada.

### Carregamento (`RecursiveUrlLoader`)
Acessa a URL inicial, segue os links diretos (`max_depth=1`) e cria um `Document` por página, com `page_content` (o texto) e `metadata` (incluindo a URL de origem).

### Divisão (`CharacterTextSplitter`)
Divide cada documento em chunks medidos em **tokens** pelo tokenizer `cl100k_base`, o mesmo usado pelos modelos da OpenAI. A sobreposição evita cortar uma ideia ao meio entre dois chunks.

### Embeddings e armazenamento (`OpenAIEmbeddings` + `PGVector`)
`OpenAIEmbeddings` transforma cada chunk em um vetor. `PGVector` cria as tabelas necessárias, se não existirem, e grava os chunks com seus vetores via `add_documents`. A string de conexão usa o driver `psycopg` (versão 3) no formato `postgresql+psycopg://`.

### Chat (`ChatOpenAI` + `similarity_search`)
Para cada pergunta, `similarity_search(pergunta, k=5)` devolve os 5 chunks mais próximos. Os textos são concatenados em um único contexto, que entra no prompt junto com a pergunta. `ChatOpenAI` gera a resposta.

---

## Tabelas criadas no PostgreSQL

O `PGVector` cria automaticamente, se não existirem:

- **`langchain_pg_collection`**: uma linha por coleção (aqui, `xadrez_wikihow`).
- **`langchain_pg_embedding`**: uma linha por chunk, com o texto (`document`), o vetor (`embedding`), os metadados (`cmetadata`, em JSONB) e a referência à coleção.

Para inspecionar os dados:

```sql
SELECT count(*) FROM langchain_pg_embedding;
SELECT left(document, 80) FROM langchain_pg_embedding LIMIT 5;
```

---

## Limitações e pontos de atenção

Estes são pontos conhecidos do código atual, úteis para estudo e para evoluções futuras:

1. **A ingestão roda a cada execução.** O programa sempre baixa a página e insere os chunks de novo, sem verificar se já existem. Cada execução acrescenta duplicatas à coleção, o que polui os resultados da busca e gasta créditos de embedding. Uma correção possível é usar IDs determinísticos nos chunks ou checar a coleção antes de inserir.

2. **O texto do prompt contém comentários do código.** Dentro da string do prompt (`prompt = f"""..."""`), as linhas de comentário Python (`# Monta o prompt final...`, `# A instrução "use apenas o contexto"...`) não são comentários de verdade: fazem parte do texto enviado ao modelo. Elas devem ser movidas para fora da string.

3. **`max_depth=1` pode trazer páginas que não são sobre xadrez.** Os links diretos de uma página do WikiHow incluem menus e outros artigos. Esses trechos também entram na base.

4. **Sem histórico de conversa.** Cada pergunta é respondida de forma isolada; o modelo não se lembra das perguntas anteriores.

5. **Sem tratamento de erros.** Falhas de rede, chave inválida ou banco indisponível interrompem o programa com o erro original.

6. **Import não utilizado.** A linha `DocugamiLoader` está comentada e pode ser removida.

7. **Credenciais de exemplo.** Os valores de `.env.example` estão vazios de propósito. Nunca publique o `.env` real.

8. **Conteúdo externo.** A página é do WikiHow e está sujeita aos termos de uso do site. Use o conteúdo apenas para fins de estudo.

---

## Licença

Projeto didático. Adicione aqui a licença que preferir.
