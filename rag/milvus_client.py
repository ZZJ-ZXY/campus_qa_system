from __future__ import annotations

from pymilvus import MilvusClient

from base.config import config
from base.logger import logger


def connect_milvus() -> MilvusClient:
    """连接Milvus并确认服务可用。"""
    uri = config.MILVUS_URI

    try:
        client = MilvusClient(uri=uri)
        databases = client.list_databases()
    except Exception:
        logger.exception(
            "Milvus连接失败：%s",
            uri,
        )
        raise

    logger.info(
        "Milvus连接成功：%s，数据库数量=%d",
        uri,
        len(databases),
    )
    return client
def ensure_milvus_database(
    client: MilvusClient,
    database_name: str | None = None,
) -> str:
    """确保Milvus数据库存在，并切换到该数据库。"""
    target_database = (
        database_name
        if database_name
        else config.MILVUS_DATABASE_NAME
    )

    try:
        databases = client.list_databases()

        if target_database not in databases:
            client.create_database(
                db_name=target_database
            )
            logger.info(
                "Milvus数据库创建成功：%s",
                target_database,
            )
        else:
            logger.info(
                "Milvus数据库已存在：%s",
                target_database,
            )

        client.using_database(target_database)
    except Exception:
        logger.exception(
            "Milvus数据库创建或切换失败：%s",
            target_database,
        )
        raise

    return target_database

from pymilvus import DataType


def ensure_milvus_collection(
    client: MilvusClient,
    embedding_dimension: int,
    collection_name: str | None = None,
) -> str:
    """确保向量集合存在。"""
    target_collection = (
        collection_name
        if collection_name
        else config.MILVUS_COLLECTION_NAME
    )

    if embedding_dimension <= 0:
        raise ValueError("向量维度必须大于0")

    try:
        if client.has_collection(target_collection):
            logger.info(
                "Milvus集合已存在：%s",
                target_collection,
            )
            return target_collection

        schema = client.create_schema(
            auto_id=False,
            enable_dynamic_field=True,
        )

        schema.add_field(
            field_name="id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=100,
            description="子块唯一ID",
        )
        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=65535,
            description="子块正文",
        )
        schema.add_field(
            field_name="dense_vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=embedding_dimension,
            description="BGE-M3稠密向量",
        )
        schema.add_field(
            field_name="sparse_vector",
            datatype=DataType.SPARSE_FLOAT_VECTOR,
            description="BGE-M3稀疏向量",
        )
        schema.add_field(
            field_name="parent_id",
            datatype=DataType.VARCHAR,
            max_length=100,
            description="父块ID",
        )
        schema.add_field(
            field_name="parent_content",
            datatype=DataType.VARCHAR,
            max_length=65535,
            description="父块完整正文",
        )
        schema.add_field(
            field_name="source",
            datatype=DataType.VARCHAR,
            max_length=32,
            description="业务分类",
        )
        schema.add_field(
            field_name="file_name",
            datatype=DataType.VARCHAR,
            max_length=255,
            description="原始文件名",
        )
        schema.add_field(
            field_name="timestamp",
            datatype=DataType.VARCHAR,
            max_length=50,
            description="文档加载时间",
        )

        index_params = client.prepare_index_params()

        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_index",
            index_type="IVF_FLAT",
            metric_type="IP",
            params={"nlist": 128},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_build": 0.2},
        )

        client.create_collection(
            collection_name=target_collection,
            schema=schema,
            index_params=index_params,
        )
    except Exception:
        logger.exception(
            "Milvus集合创建失败：%s",
            target_collection,
        )
        raise

    logger.info(
        "Milvus集合创建成功：%s，向量维度=%d",
        target_collection,
        embedding_dimension,
    )
    return target_collection

def upsert_milvus_records(
    client: MilvusClient,
    records: list[dict],
    collection_name: str | None = None,
) -> object:
    """批量写入或更新Milvus记录。"""
    target_collection = (
        collection_name
        if collection_name
        else config.MILVUS_COLLECTION_NAME
    )

    if not records:
        logger.warning("没有需要写入Milvus的记录")
        return None

    try:
        result = client.upsert(
            collection_name=target_collection,
            data=records,
        )
        client.flush(
            collection_name=target_collection,
        )
    except Exception:
        logger.exception(
            "Milvus记录写入失败：%s",
            target_collection,
        )
        raise

    logger.info(
        "Milvus记录写入完成：collection=%s, count=%d",
        target_collection,
        len(records),
    )
    return result