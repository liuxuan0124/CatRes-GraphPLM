#!usr/bin/perl -w
############################################################################
#打印一个向量，一维和或二维的,需要输入这个数组本身
############################################################################
package print_vector;
BEGIN{}

sub print_vector
{
	my(@vector)=@_;
	my $chain_len=scalar(@vector);
	my $i=0;
	my $j=0;
	my $fea_num=0;
	
	if($#{$vector[0]}+1>0)                ####判断一行的特征数目
	{
		$fea_num=$#{$vector[0]}+1;
	}
	else
	{
		$fea_num=1;
	}
	
	if($fea_num==1)
	{
		for($i=0;$i<$chain_len;$i++)
		{
			print "$i  $vector[$i]\n";
		}
	}
	else
	{
		for($i=0;$i<$chain_len;$i++)
		{
			print "$i  ";
			for($j=0;$j<$fea_num;$j++)
			{
				printf("%d:%.4f ",$j,$vector[$i][$j]);
			}
			print "\n";
		}
	}
	
}
return 1;
END{}