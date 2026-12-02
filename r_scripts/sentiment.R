# Usage: Rscript sentiment.R processed.tsv outputs_dir
suppressPackageStartupMessages({library(readr);library(dplyr);library(tm);library(syuzhet);library(ggplot2);library(wordcloud);library(lubridate)})
a <- commandArgs(trailingOnly=TRUE); inp <- a[1]; out <- a[2]
df <- read_tsv(inp, col_names=c("key","Product_ID","Product_Name","Customer_ID","Review_Text","Rating","Review_Date"),
               col_types=cols(.default="c"), quote="")
df$Rating <- as.numeric(df$Rating)
# Text cleaning: lowercase, strip punctuation/special chars/digits, remove stop words
clean <- function(x){ x <- tolower(x); x <- gsub("[^a-z ]", " ", x); x <- removeWords(x, stopwords("en")); trimws(gsub("\\s+", " ", x)) }
df$Clean_Text <- clean(df$Review_Text)
# Sentiment scoring: Bing lexicon (+1 per positive word, -1 per negative word) on lowercased,
# punctuation-free text. Negation ("not good") is NOT modelled - known limitation.
light <- trimws(gsub("\\s+"," ", gsub("[^a-z ]"," ", tolower(df$Review_Text))))
df$Score <- get_sentiment(light, method="bing")
df$Sentiment <- ifelse(df$Score > 0, "Positive", ifelse(df$Score < 0, "Negative", "Neutral"))
write_csv(df %>% select(-key), file.path(out, "analyzed.csv"))
dict <- get_sentiment_dictionary("bing")
toks <- strsplit(df$Clean_Text, " "); w <- table(unlist(toks)); w <- w[names(w) != ""]
wf <- data.frame(word=names(w), n=as.integer(w), stringsAsFactors=FALSE) %>% inner_join(dict, by="word")
pos <- wf %>% filter(value > 0) %>% arrange(desc(n)) %>% head(20)
neg <- wf %>% filter(value < 0) %>% arrange(desc(n)) %>% head(20)
write_csv(pos, file.path(out, "pos_words.csv")); write_csv(neg, file.path(out, "neg_words.csv"))
cols <- c(Positive="#2e9e5b", Negative="#d64545", Neutral="#8b95a5")
sv <- function(p, f, width=8, height=5) ggsave(file.path(out, f), p, width=width, height=height, dpi=150, bg="white")

# 1) Sentiment distribution: a clearly labelled pie chart with percentages.
sent_counts <- as.data.frame(table(factor(df$Sentiment, levels=c("Positive", "Negative", "Neutral"))))
names(sent_counts) <- c("Sentiment", "Count")
sent_counts$Percent <- 100 * sent_counts$Count / sum(sent_counts$Count)
sent_counts$Label <- paste0(sprintf("%.1f", sent_counts$Percent), "%")
pie <- ggplot(sent_counts, aes(x="", y=Count, fill=Sentiment)) +
  geom_col(width=1, colour="white", linewidth=1) + coord_polar(theta="y") +
  geom_text(aes(label=Label), position=position_stack(vjust=0.5), colour="white", fontface="bold", size=5) +
  scale_fill_manual(values=cols, drop=FALSE) +
  theme_void(base_size=13) + labs(title="Sentiment Distribution", fill="Sentiment") +
  theme(plot.title=element_text(face="bold", hjust=0.5, size=16), legend.position="bottom")
sv(pie, "sentiment_dist.png", 7, 5)

# 2) Product-wise sentiment: grouped horizontal bars show review counts (not proportions).
top <- names(sort(table(df$Product_Name), decreasing=TRUE))[1:min(10, n_distinct(df$Product_Name))]
product_counts <- df %>% filter(Product_Name %in% top) %>%
  count(Product_Name, Sentiment) %>%
  mutate(Sentiment=factor(Sentiment, levels=c("Positive", "Neutral", "Negative")))
prod_plot <- ggplot(product_counts, aes(x=reorder(Product_Name, n, FUN=sum), y=n, fill=Sentiment)) +
  geom_col(position=position_dodge(width=0.78), width=0.7) + coord_flip() +
  scale_fill_manual(values=cols, drop=FALSE) +
  theme_minimal(base_size=12) + labs(title="Product-wise Sentiment Comparison", x=NULL, y="Number of reviews", fill="Sentiment") +
  theme(plot.title=element_text(face="bold", size=15), legend.position="bottom", panel.grid.minor=element_blank())
sv(prod_plot, "product_sentiment.png", 9, 6)

# 3) Rating distribution.
rating_plot <- ggplot(df, aes(factor(Rating))) + geom_bar(fill="#4a6fa5", width=0.7) +
  geom_text(stat="count", aes(label=after_stat(count)), vjust=-0.4, size=3.5) +
  theme_minimal(base_size=12) + labs(title="Customer Rating Distribution", x="Star rating", y="Number of reviews") +
  theme(plot.title=element_text(face="bold", size=15), panel.grid.minor=element_blank())
sv(rating_plot, "rating_dist.png", 7, 5)

# 4) Sentiment trend over time.
d <- df %>% mutate(m=floor_date(as.Date(Review_Date), "month")) %>% filter(!is.na(m)) %>% count(m, Sentiment)
if (nrow(d) > 0) {
  trend_plot <- ggplot(d, aes(m, n, colour=Sentiment, group=Sentiment)) + geom_line(linewidth=1) + geom_point(size=2) +
    scale_colour_manual(values=cols, drop=FALSE) + theme_minimal(base_size=12) +
    labs(title="Customer Sentiment Trend", x="Review month", y="Number of reviews", colour="Sentiment") +
    theme(plot.title=element_text(face="bold", size=15), legend.position="bottom")
  sv(trend_plot, "trend.png", 9, 5)
}

# 5) Separate positive and negative word clouds, using the Bing lexicon.
make_cloud <- function(words, counts, filename, palette) {
  keep <- !is.na(words) & words != "" & !is.na(counts) & counts > 0
  words <- words[keep]; counts <- counts[keep]
  png(file.path(out, filename), width=1200, height=850, res=140, bg="white")
  if (length(words) > 0) {
    wordcloud(words, counts, max.words=100, random.order=FALSE, scale=c(4, 0.8), colors=palette)
  } else {
    plot.new(); text(0.5, 0.5, "No matching words found", cex=1.5)
  }
  dev.off()
}
positive_words <- wf %>% filter(value > 0) %>% arrange(desc(n))
negative_words <- wf %>% filter(value < 0) %>% arrange(desc(n))
make_cloud(positive_words$word, positive_words$n, "positive_wordcloud.png", c("#176b3a", "#2e9e5b", "#65b985", "#9acfae"))
make_cloud(negative_words$word, negative_words$n, "negative_wordcloud.png", c("#9d2424", "#d64545", "#e77b7b", "#f0aaaa"))
# Keep the original combined word cloud for backward compatibility.
all_words <- wf %>% arrange(desc(n)) %>% head(100)
make_cloud(all_words$word, all_words$n, "wordcloud.png", RColorBrewer::brewer.pal(8, "Dark2"))
cat("R analysis done:", nrow(df), "reviews\n")
