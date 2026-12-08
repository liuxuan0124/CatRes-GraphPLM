#!usr/bin/perl -w
############################################################################
###输入写入地址，一行特征数，特征矩阵。把特征矩阵写入地址指向的文件
############################################################################
package write_svm_format;
BEGIN{}

sub write_svm_format
{
	my($dir_out,$dir_cat,@vector)=@_;
	my $chain_len=scalar(@vector);
	my $i=0;
	my $j=0;
	my $fea_num=0;
	my @cat_list=();
	my $raw;
	
		
	if($#{$vector[0]}+1>0)                ####判断一行的特征数目
	{
		$fea_num=$#{$vector[0]}+1;
	}
	else
	{
		$fea_num=1;
	}
	
	open(CAT,$dir_cat)||die "Can not open file: $dir_cat in package write_svm_format\n";
	$i=0;
	while($raw=<CAT>)             ####读出催化位点list
	{
		$raw=~s/\n|\r//g;
		$cat_list[$i]=$raw;
		$i++;
	}
	close(CAT);
	
	open(OUT,">".$dir_out)||die "Can not open file: $dir_out in the write_vector.pm\n";
	
	if($fea_num==1)
	{
		for($i=0;$i<$chain_len;$i++)
		{
			print OUT "$cat_list[$i] 1:$vector[$i]\n";
		}
	}
	else
	{
		for($i=0;$i<$chain_len;$i++)
		{
			print OUT "$cat_list[$i]  ";
			for($j=0;$j<$fea_num;$j++)
			{
				printf(OUT  "%d:%.4f ",$j+1,$vector[$i][$j]);
			}
			print OUT "\n";
		}
	}
	close(OUT);
}
return 1;
END{}