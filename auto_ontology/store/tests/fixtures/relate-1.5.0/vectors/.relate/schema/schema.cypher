CREATE RANGE INDEX `vector_database_name` FOR (n:`Vector`) ON (n.`database_name`);
CREATE CONSTRAINT `vector_id` FOR (n:`Vector`) REQUIRE (n.`id`) IS UNIQUE;
CREATE CONSTRAINT `vector_store_id` FOR (n:`VectorStore`) REQUIRE (n.`id`) IS UNIQUE;
