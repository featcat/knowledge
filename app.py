import os
import hashlib
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

from flask import Flask, request, render_template, jsonify, redirect, url_for
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder
import docx
import PyPDF2
import chardet

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# 初始化模型
print("Loading embedding model...")
embedding_model = SentenceTransformer('shibing624/text2vec-base-chinese')
print("Loading cross-encoder model...")
cross_encoder = CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')

# 初始化ChromaDB
data_dir = Path("./data")
data_dir.mkdir(exist_ok=True)

client = chromadb.PersistentClient(
    path=str(data_dir),
    settings=Settings(
        anonymized_telemetry=False,
        allow_reset=True
    )
)

# 获取或创建集合
collection = client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"}
)

class DocumentProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text(self, file_path: str) -> str:
        """从文件中提取文本"""
        try:
            # 根据文件扩展名判断文件类型
            file_extension = file_path.lower().split('.')[-1]
            
            if file_extension == 'pdf':
                return self._extract_pdf(file_path)
            elif file_extension in ['docx', 'doc']:
                return self._extract_docx(file_path)
            elif file_extension in ['txt', 'md', 'py', 'js', 'html', 'css', 'json', 'xml']:
                return self._extract_text(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
        except Exception as e:
            print(f"Error extracting text from {file_path}: {e}")
            return ""
    
    def _extract_pdf(self, file_path: str) -> str:
        """提取PDF文本"""
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    
    def _extract_docx(self, file_path: str) -> str:
        """提取Word文档文本"""
        doc = docx.Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    
    def _extract_text(self, file_path: str) -> str:
        """提取纯文本文件"""
        with open(file_path, 'rb') as file:
            raw_data = file.read()
            encoding = chardet.detect(raw_data)['encoding']
        
        with open(file_path, 'r', encoding=encoding) as file:
            return file.read()
    
    def chunk_text(self, text: str) -> List[str]:
        """将文本分割成块"""
        if not text.strip():
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            
            # 如果不是最后一个块，尝试在句号、换行符等处断开
            if end < text_length:
                for sep in ['。', '！', '？', '\n', '.', '!', '?']:
                    last_sep = text.rfind(sep, start, end)
                    if last_sep > start:
                        end = last_sep + 1
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - self.chunk_overlap
        
        return chunks

processor = DocumentProcessor()

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """上传文档"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'}), 400
    
    file = request.files['file']
    project = request.form.get('project', 'default')
    module = request.form.get('module', 'default')
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # 保存上传的文件
        filename = file.filename
        temp_path = os.path.join('./temp', filename)
        os.makedirs('./temp', exist_ok=True)
        file.save(temp_path)
        
        # 提取文本
        text = processor.extract_text(temp_path)
        if not text.strip():
            return jsonify({'error': 'Could not extract text from file'}), 400
        
        # 分割文本
        chunks = processor.chunk_text(text)
        if not chunks:
            return jsonify({'error': 'No text chunks generated'}), 400
        
        # 生成向量并存储
        embeddings = embedding_model.encode(chunks)
        
        ids = []
        metadatas = []
        documents = []
        
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = hashlib.md5(f"{filename}_{i}_{chunk[:50]}".encode()).hexdigest()
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({
                'project': project,
                'module': module,
                'filename': filename,
                'chunk_index': i,
                'created_at': datetime.now().isoformat()
            })
        
        # 批量添加到向量数据库
        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas
        )
        
        # 清理临时文件
        os.remove(temp_path)
        
        return jsonify({
            'message': f'Successfully processed {len(chunks)} chunks from {filename}',
            'chunks_count': len(chunks)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/search', methods=['POST'])
def search():
    """搜索知识库"""
    data = request.get_json()
    query = data.get('query', '')
    limit = data.get('limit', 10)
    project_filter = data.get('project')
    module_filter = data.get('module')
    
    if not query.strip():
        return jsonify({'error': 'Query cannot be empty'}), 400
    
    try:
        # 构建过滤条件
        where_clause = {}
        if project_filter:
            where_clause['project'] = project_filter
        if module_filter:
            where_clause['module'] = module_filter
        
        # 向量搜索
        query_embedding = embedding_model.encode([query])
        
        search_kwargs = {
            'query_embeddings': query_embedding.tolist(),
            'n_results': min(limit * 2, 50)  # 获取更多结果用于重排序
        }
        
        if where_clause:
            search_kwargs['where'] = where_clause
        
        results = collection.query(**search_kwargs)
        
        if not results['documents'][0]:
            return jsonify({'results': []})
        
        # 使用cross-encoder重排序
        documents = results['documents'][0]
        metadatas = results['metadatas'][0]
        distances = results['distances'][0]
        
        # 准备cross-encoder输入
        pairs = [(query, doc) for doc in documents]
        cross_scores = cross_encoder.predict(pairs)
        
        # 组合结果并按cross-encoder分数排序
        combined_results = []
        for i, (doc, metadata, distance, cross_score) in enumerate(
            zip(documents, metadatas, distances, cross_scores)
        ):
            combined_results.append({
                'document': doc,
                'metadata': metadata,
                'similarity_score': 1 - distance,  # 转换为相似度分数
                'relevance_score': float(cross_score),
                'combined_score': float(cross_score) * 0.7 + (1 - distance) * 0.3
            })
        
        # 按组合分数排序并限制结果数量
        combined_results.sort(key=lambda x: x['combined_score'], reverse=True)
        final_results = combined_results[:limit]
        
        return jsonify({'results': final_results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats')
def get_stats():
    """获取数据库统计信息"""
    try:
        count = collection.count()
        
        # 获取所有元数据以进行统计
        if count > 0:
            all_data = collection.get()
            metadatas = all_data['metadatas']
            
            projects = set()
            modules = set()
            filenames = set()
            
            for metadata in metadatas:
                projects.add(metadata.get('project', 'unknown'))
                modules.add(metadata.get('module', 'unknown'))
                filenames.add(metadata.get('filename', 'unknown'))
            
            return jsonify({
                'total_chunks': count,
                'unique_projects': len(projects),
                'unique_modules': len(modules),
                'unique_files': len(filenames),
                'projects': list(projects),
                'modules': list(modules)
            })
        else:
            return jsonify({
                'total_chunks': 0,
                'unique_projects': 0,
                'unique_modules': 0,
                'unique_files': 0,
                'projects': [],
                'modules': []
            })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear', methods=['POST'])
def clear_database():
    """清空数据库"""
    try:
        global collection
        client.delete_collection("knowledge_base")
        collection = client.create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"}
        )
        return jsonify({'message': 'Database cleared successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/filters')
def get_filters():
    """获取过滤器选项"""
    try:
        results = collection.get(
            include=["metadatas"]
        )
        
        projects = set()
        modules = set()
        
        if results['metadatas']:
            for metadata in results['metadatas']:
                if metadata.get('project'):
                    projects.add(metadata['project'])
                if metadata.get('module'):
                    modules.add(metadata['module'])
        
        return jsonify({
            "projects": sorted(list(projects)),
            "modules": sorted(list(modules))
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)