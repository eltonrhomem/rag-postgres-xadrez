# os: dá acesso a variáveis de ambiente (os.getenv) e ao sistema operacional.
import os

# load_dotenv: lê o arquivo .env e carrega as variáveis nele definidas
# para o ambiente do processo. Assim você não precisa deixar senha e
# chave da OpenAI escritas no código.
from dotenv import load_dotenv

# BeautifulSoup: parser de HTML. Usado para extrair o texto legível
# de uma página HTML, removendo as tags.
from bs4 import BeautifulSoup

# RecursiveUrlLoader: carregador de documentos que acessa uma URL
# e, opcionalmente, segue links filhos até uma profundidade máxima.
# Devolve uma lista de objetos Document (page_content + metadata).
from langchain_community.document_loaders import RecursiveUrlLoader

# DocugamiLoader: importação não usada neste script. Pode remover
# para evitar confusão.
# from langchain_community.document_loaders import DocugamiLoader

# CharacterTextSplitter: divide documentos em pedaços (chunks) por
# caracteres. O método from_tiktoken_encoder mede o tamanho em tokens
# usando o tokenizer da OpenAI.
from langchain_text_splitters import CharacterTextSplitter

# OpenAIEmbeddings: transforma texto em vetor (embedding) usando um
# modelo da OpenAI. É o que permite a busca por similaridade.
# ChatOpenAI: cliente de chat da OpenAI. É o modelo de linguagem que
# gera a resposta final.
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# PGVector: integração do LangChain com PostgreSQL + pgvector.
# Cria e gerencia as tabelas de vetores e expõe métodos como
# add_documents e similarity_search.
from langchain_postgres import PGVector

# ============================================================
# CARREGAMENTO DO .env
# ============================================================
# Lê o .env e coloca as variáveis no ambiente. A partir daqui,
# os.getenv("OPENAI_API_KEY"), os.getenv("DB_NAME"), etc. funcionam.
load_dotenv()

# ---------- 1. Carregar a página ----------
def bs4_extractor(html: str) -> str:
    """
        Função que recebe o HTML bruto de uma página e devolve texto limpo.
        O RecursiveUrlLoader chama essa função para transformar o HTML
        em conteúdo legível antes de criar o Document.
    """

    # BeautifulSoup(html, "html.parser"): cria um objeto navegável
    # a partir do HTML, usando o parser nativo do Python.
    soup = BeautifulSoup(html, "html.parser")

    # get_text: extrai todo o texto visível.
    # separator="\n": separa os blocos de texto com quebra de linha.
    # strip=True: remove espaços em branco no início e no fim de cada bloco.

    return soup.get_text(separator="\n", strip=True)

# URL da página que vai virar a base de conhecimento do chatbot.
url = "https://pt.wikihow.com/Jogar-Xadrez-para-Iniciantes"

# RecursiveUrlLoader:
#   url: página inicial.
#   max_depth=1: carrega a página e os links diretos dela, sem ir além.
#   extractor=bs4_extractor: usa a função acima para limpar o HTML.
loader = RecursiveUrlLoader(url, max_depth=1, extractor=bs4_extractor)

# load(): executa o carregamento e devolve uma lista de Documents.
# Cada Document tem page_content (o texto) e metadata (fonte, URL, etc.).
docs = loader.load()

print(f"Páginas carregadas: {len(docs)}")

# ============================================================
# 2. DIVIDIR EM CHUNKS
# ============================================================

# from_tiktoken_encoder: cria um splitter que mede o tamanho em tokens
# usando o tokenizer cl100k_base (o mesmo dos modelos da OpenAI).
# chunk_size=500: cada chunk tem no máximo ~500 tokens.
# chunk_overlap=50: chunks vizinhos compartilham 50 tokens, para não
# cortar uma ideia no meio.
splitter = CharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base", chunk_size=500, chunk_overlap=50)

# split_documents: aplica o splitter a cada Document e devolve uma
# lista de Documents menores (os chunks).
chunks = splitter.split_documents(docs)

# Mostra quantos chunks foram gerados.
print(f"Total de chunks: {len(chunks)}")

# ============================================================
# 3. CONFIGURAR EMBEDDINGS E PGVECTOR
# ============================================================

# OpenAIEmbeddings: objeto que sabe transformar texto em vetor.
# model: modelo de embedding. text-embedding-3-small gera vetores
# de 1536 dimensões.
# api_key: lida do .env.
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=os.getenv("OPENAI_API_KEY"))

# String de conexão no formato do SQLAlchemy.
# postgresql+psycopg://: usa o driver psycopg (versão 3), que é o
# que o langchain-postgres espera.
# user:password@host:port/dbname: credenciais e endereço do banco.
connection = (
    f"postgresql+psycopg://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
    f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
)

# PGVector: cria o objeto que gerencia a coleção vetorial.
# embeddings: o objeto que gera os vetores.
# collection_name: nome lógico da coleção. Várias coleções podem
# coexistir no mesmo banco.
# connection: string de conexão.
# use_jsonb=True: guarda metadados em coluna JSONB, mais flexível.
vector_store = PGVector(
    embeddings=embeddings,
    collection_name="xadrez_wikihow",
    connection=connection,
    use_jsonb=True,
)


# ============================================================
# 4. INSERIR OS CHUNKS
# ============================================================

# add_documents: para cada chunk, gera o embedding e insere no banco.
# O PGVector cria automaticamente as tabelas langchain_pg_collection
# e langchain_pg_embedding, se não existirem.
vector_store.add_documents(chunks)
print("Chunks inseridos no PostgreSQL")


# ============================================================
# 5. LOOP DO CHATBOT
# ============================================================

# ChatOpenAI: instancia o modelo de linguagem que vai responder.
# model: gpt-4o-mini (barato e rápido).
# temperature=0: respostas mais determinísticas, menos criativas.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
print("\nChatbot de xadrez iniciado. Digite 'sair' para encerrar.\n")

# Loop infinito: o chatbot fica ativo até o usuário digitar sair.
while True:
    # input: lê a linha digitada pelo usuário.
    # strip(): remove espaços em branco no início e no fim.
    pergunta = input("Você: ").strip()

    if pergunta.lower() in ("sair", "exit", "quit"):
        print("Encerrando o chatbot. Até mais!")
        break

    if not pergunta:
        continue

    # similarity_search: gera o embedding da pergunta e busca no
    # banco os k=5 chunks com vetores mais próximos (mais parecidos).
    # Devolve uma lista de Documents.
    resultados = vector_store.similarity_search(pergunta, k=5)

    # Junta o texto dos 5 chunks em uma única string, separados por
    # duas quebras de linha. Esse é o contexto que vai para o LLM.
    contexto = "\n\n".join(doc.page_content for doc in resultados)

    prompt = f"""Responda à pergunta usando apenas o contexto abaixo.
    Se a resposta não estiver no contexto, diga que não sabe.

    Contexto:
    {contexto}

    # Monta o prompt final: instrução + contexto recuperado + pergunta.
    # A instrução "use apenas o contexto" reduz alucinação.

    Pergunta: {pergunta}
    """

    # invoke: envia o prompt ao modelo e devolve a resposta.
    # O resultado é um objeto com .content (o texto da resposta).
    
    resposta = llm.invoke(prompt)

    # Mostra a resposta do bot.
    print(f"\nBot: {resposta.content}\n")
    print("-----------------------------------------------------------------------------------------------------------------")